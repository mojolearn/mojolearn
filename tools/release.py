#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE COMMAND FOR A RELEASE (2026-09-22): docs/RELEASE_CHECKLIST.md, walked.

    pixi run release 0.8.15 --plan             THE pre-release read: one decision with a reason per row; runs nothing
    pixi run release 0.8.15 --status           per pipeline, leg and column: done, failed, owed
    pixi run release 0.8.15 --report           one row per requirement and step: passed, reused, failed,
                                               missing-execution, blocked-provenance, not-applicable, waived
    pixi run release 0.8.15                    everything up to publication
    pixi run release 0.8.15 --publish pypi     ... and the TestPyPI rehearsal, publish, finish line (hashes), the
                                               published check (one CPU job on GitHub), record

There is no release dry run in the flow (Andrew 2026-11-27): --plan alone is the pre-release read. --dry-run
remains only for the tool tests that walk the step graph.

THE ONE VERIFICATION IS THE CORE VERIFY (lane verify-in-core, 2026-12-08; AGENTS.md "The old Python-only code is
not used", "Verify once, before the release"): the core verify (core/core_verify.mojo through the C library of the
frozen source, tools/record_identity_column.sh) on every device, the CPU column first (identity-cpu), the Apple
column in gate-apple, the GPU columns on the held boxes in gate-nvidia (sm_89 and the PTX column sm_80) and gate-amd
(gfx942), then identity-admit: every column admissible and equal to the CPU column by the core's own compare. Nothing
of the old Python package or its harness runs (CoreVerifyColumns below). Linux builds where the source's binding
layout fits (see LINUX BUILD BACKENDS below), gpu-column-* and macos-smoke run nothing, macos-build packs with
--build-only, every publish takes bindings/pypi/release_linux_publish.sh --preverified (validation_profile=
preverified, qualification_reuse in the manifest, no receipt), and the rehearsal skips python-tests and the GPU-box
leg dry-runs. --gpu-smoke (the old wheel smokes) is refused.

LINUX BUILD BACKENDS (--build-backend; default `github` for either binding
layout, Andrew 2026-10-26: compiling never uses paid rentals):
  layout       default   also allowed          without --gpu-smoke
  merged       github    cpu-box, gpu-legs     github, cpu-box
  per-binding  github    cpu-box, gpu-legs     github, cpu-box
  github    tools/release_github_build.py on GitHub's free runners (4 vCPU,
            15 GB), no rental. Merged: one shard job per merged compile (the
            cpu box's exact compile, so its bytes and keys), with swap sized
            from the compile's recorded peak (UNIT_PEAK_GIB); per-binding:
            each set's builds split over shard jobs.
  cpu-box   tools/release_linux_build.sh, one RunPod CPU pod per set, no GPU
            (a paid rental, opt-in by name). Merged: 16 vCPU cpu5m/cpu3m
            (>= 64 GB), one merged compile at a time under a 64 GiB cap;
            per-binding: 32 vCPU cpu5g..cpu3m.
  gpu-legs  the RunPod NVIDIA and DigitalOcean AMD GPU boxes.

SEVERABLE PIPELINES (2026-09-25). After the common steps a release is five
build pipelines that run at once in one invocation. Before any publication,
both vendor candidate gates must pass for the actual packed wheel hashes:
  macos       macos-build -> macos-smoke -> publish-macos
  core-linux  linux-builds -> linux-wait -> linux-assemble -> linux-pack
              -> publish-core-linux (mojolearn-core; FIRST on Linux)
  nvidia      gpu-column-nvidia -> publish-nvidia (after publish-core-linux; the one
              NVIDIA wheel carries native sm_89 and PTX sm_80, Andrew 2026-11-05)
  amd         gpu-column-amd -> publish-amd (after publish-core-linux)
  meta-linux  publish-meta-linux (the file-free Linux `mojolearn`; LAST, after
              publish-core-linux, publish-nvidia AND publish-amd)

THIS STEP GRAPH IS NOT RUN (lane old-python-release, 2026-12-08; Andrew: "DO NOT USE OLD PYTHON ONLY CODE"). It builds,
packs, installs and smokes the OLD Python package (bindings/mojolearn, its Python doors, bindings/merged_build.sh).
`python3 tools/release.py ...` and `pixi run release ...` run tools/release_capi.py: the release of the core's C
library and the Python adapter over it. The Release class below is kept only until its deletion with the old package
and its tests (owed deletion list: ~/mojolearn-evidence/briefs-20261208/old-python-release-RESULT.md).

ONE IDENTITY CHECK PER RELEASE (Andrew 2026-10-10: identity runs ONCE; a mismatch is a bug to fix, never a reason to rerun).
identity-admit's admission of the core verify columns (each admissible, each equal to the CPU column) IS the
release's identity check; a column runs once per frozen source (its receipt under <commit12>/core-verify/). The
finish line and the record cover whichever platforms are published, and run again when another is. The
run ends with every outcome and exits non-zero if any did not publish. A
pipeline is PIPELINES' named builds, checks and one publish.

THE SHIPPED SOURCE AND THE RELEASE TOOLING ARE TWO COMMITS. freeze-commit pins
the source commit in state.json and it never moves because main moved:
publication ships exactly it, and only `--refreeze` moves it to HEAD. This
script and everything it drives (the leg runners, the guards, the wheel smoke,
the publisher) run from THIS checkout, the tooling checkout, normally current
main. Steps that read the source (the macOS build, the pack,
the rehearsal) run in the source checkout: this one when
HEAD is the source commit, else a detached worktree of it under
<version>/source/<commit12>/ (or --source-checkout). A build leg's box gets
the SOURCE archive plus the route overlay (tools/release_tooling.py,
tools/route_overlay_lib.sh): the tooling copy of each box-side tool that
differs, never a file of the source inventory. Every leg, column and record
names both commits (source_commit, tooling_commit and the overlay digests).

RESULTS ARE KEYED TO WHAT THEY BUILT. A completed build leg of an earlier
freeze is taken under a new one when, and only when, its set identity
(release_reuse.set_identity: every binding identity of the set, the host
bindings and the runtime closure) and its build tooling digest equal this
freeze's; its bytes then enter the pack through reuse.json with their origin
(built from X, admitted for Y), and anything unequal or unreadable rebuilds.
A GPU column is taken only for a byte-identical wheel (sha256) and the same
lane selection, and is diffed again against this release's references. Every
leg and column result is recorded once in the PASS LEDGER in R2
(tools/release_ledger.py); a ledger PASS is admitted only when its evidence is
on this machine and verifies.

State lives in ~/mojolearn-evidence/release/<version>/state.json
(MOJOLEARN_EVIDENCE_ROOT moves it); everything after the freeze is under
<version>/<commit12>/. A step is done when its OUTPUT checks out (a wheel of the
right commit, a PASSED receipt for that wheel's sha256, the file on PyPI), not merely because the state file says
so. A rerun resumes only what is not done.

THE STEPS
  box-stock          FIRST: every GPU a selected gate step still OWES (not held, not passed, no box job of that
                     vendor in the advance store) is looked up in the providers' read-only listings
                     (nvidia_central.sh stock; amd: do_amd_steward.sh stock, then hotaisle_amd.sh stock, in the
                     --amd-provider order). A vendor with no stock stops only its
                     own gate (state stock_owed / box_owed; gate-<vendor> fails "owed: <vendor>"); everything
                     else runs and identity-admit stops with "owed: <vendor>" (2026-12-01)

EVERY CHECK RUNS ONCE PER CONTENT (AGENTS.md part 4, Andrew 2026-12-01). A core verify column runs once per frozen
source: every library of it is built from that source, so its receipt (<commit12>/core-verify/<column>.json, rc 0
and admissible=yes with its evidence present) is reused by any rerun of the same freeze. (The advance store of the
old wheel records, taken by content key, went with the old harness: d644b934fd.)
  freeze-version     _version.py and pyproject.toml say <version> (edited if not)
  freeze-changelog   CHANGELOG.md has `## <version> (published YYYY-MM-DD)`; the
                     prose is the releaser's, so a missing entry stops here
  freeze-docs-facts  pixi run write-docs-facts (marked spans)
  freeze-commit      commit exactly those files if they changed, push, and
                     freeze HEAD (the tree must be clean and pushed). Once
                     frozen, the four freeze steps only check the frozen source
  identity-at-freeze IDENTITY ONCE, ON THE FROZEN SOURCE (Andrew 2026-11-05), before anything is
                     built or rented: the core verify table compiled into every library
                     (core/verify_table.mojo) is what the frozen references give
                     (tools/ops/gen_verify_table.py --check); a stale table stops here
  identity-cpu       THE CPU COLUMN FIRST, on this machine, from the host library of the frozen source
                     (--core-lib-dir, default <source>/build/capi): tools/record_identity_column.sh cpu. A record
                     that moves or adds a reference HOLDS the release (the recorded files under
                     <commit12>/core-verify/proposed/: commit them, --refreeze); gate-boxes needs it, so nothing
                     is rented before the CPU column passed
  rehearsal          pixi run release-rehearsal in the source checkout, logs kept
  readiness          (common, right after freeze-commit, beside cross-compile) the frozen dependency
                     analysis (release_requirements -> release_requirement_dependencies.expand_catalog)
                     through release_requirement_dependencies.prefetch: its frozen snapshots on every core
                     (os.cpu_count(); MOJOLEARN_ADMISSION_JOBS / _WORKER override), into the content-keyed
                     cache that linux-builds and every later ledger read then hit. linux-builds AND
                     macos-build need it, so it never competes with the macOS wheel build for the Mac
  cross-compile      (core-linux, a rented build backend only) dispatch
                     .github/workflows/cross-compile-check.yml on the frozen
                     commit against the previous release's source commit and
                     wait: every changed Linux GPU binding x tier x arch
                     compiled on GitHub's free runners in parallel. Any FAIL,
                     TIMEOUT, STALLED or MISSING job stops the Linux pipelines
                     by name, and linux-builds waits for it, so no box (cpu-box,
                     gpu-legs) is rented before it passes. On the default
                     `github` backend it is NOT RUN (lane xcc-retire-1,
                     2026-11-27: linux-builds compiles the same sources for the
                     same targets on the same runners, so it compiled every
                     changed binding twice): each build leg names a failed build
                     by binding, tier and arch with its first compiler errors and
                     stops a STALLED compile after 240 s (tools/compile_watch.py)
  reuse-plan         tools/release_reuse.py: for every binding of every set
                     (cuda sm_89, the cuda sm_80 PTX slot, hip gfx942, the host bindings,
                     the runtime closure, the macOS wheel) REUSE the bytes the
                     last PUBLISHED release shipped when the binding's identity
                     (source closure, toolchain, flags, builder scripts as they
                     run after the overlay, box image or Apple toolchain) is
                     unchanged, else BUILD; then WHOLE FAMILIES (tools/release_families.py,
                     AGENTS.md part 4): a family with one BUILD binding, or sharing a merged
                     file with one, builds every binding on every target and records its
                     lanes on every device; an unchanged family ships the published bytes
                     and keeps its recorded columns (--rebuild-all: everything builds)
  linux-builds       a leg per Linux set that has a binding to BUILD, all
                     launched AT ONCE, detached, unless the leg is done at this
                     freeze or a completed leg of an earlier freeze has the same
                     set identity and build tooling (taken, not launched), on
                     the backend LINUX BUILD BACKENDS above names: `github`
                     (GitHub's free runners) by default, `cpu-box` (RunPod CPU
                     pods) by name. The
                     --gpu-smoke backend `gpu-legs` builds on the GPU boxes: RunPod
                     NVIDIA (walking NVIDIA_WALK on no stock) and a DigitalOcean
                     MI325X (--amd-build-provider do|cpu-box or
                     MOJOLEARN_AMD_PROVIDER pins one)
  macos-build        --macos-build-backend github (the default, lane mac-speed-1 2026-11-27): tools/apple_github_build.py
                     run, .github/workflows/apple-release-build.yml on GitHub's FREE STANDARD macos-15 runners (never
                     a larger/xlarge label, a self-hosted runner or a rented Mac): one job per merged file at once,
                     keys looked up in R2, the pack and its gates there; the wheel, macos-build.log and
                     macos-bincache/ come home. --macos-build-backend laptop: mac_slot --slots 4 run --
                     build_release_wheel.sh, byte LM on, in ONE fixed tree (<release root>/macos-build-tree) so the
                     cache keys (repo_path) hit across freezes
  macos-smoke        runs nothing (the Apple column is the core verify in gate-apple)
  gate-apple         THE APPLE COLUMN of the core verify on this Mac under the Metal lock (the metal library of
                     the frozen source, --core-lib-dir), then the installed-wheel framework adapter smoke
                     (tools/adapter_gate.py): the macOS wheel in a fresh venv, torch and the front-ends installed
                     from its extras, tools/adapter_wheel_smoke.py --device mps under the Metal lock; only PASSED
                     passes (NO_FRAMEWORK fails); receipt <version>/<commit12>/gate-apple/adapters/;
                     MOJOLEARN_RELEASE_ADAPTERS=0 skips the adapters; then runtime-apple
  linux-wait         every launched leg finished, its proof complete for this
                     commit, its route overlay verified on the box, and every
                     host binding byte-identical across the legs (taken ones too);
                     a host byte mismatch with identical recorded inputs is
                     composed from the host owner leg (release_reuse.HOST_LEG)
                     by tools/release_host_composition.py into
                     <commit12>/host-composition/, receipt in the state
  linux-assemble     the set directories the packer packs: a leg's set, a taken
                     leg's set, or one synthesized from the published wheel
  linux-pack         pixi run -e pkg pack-linux-wheel --profile release-split
                     (--host-composition <receipt> when linux-wait composed)
                     (the core, the plugins and the Linux mojolearn), audit.sh,
                     strip, split_audit
  gpu-column-nvidia  } run nothing: the GPU columns are the core verify in gate-nvidia / gate-amd
  gpu-column-amd     }
  testpypi-rehearsal BEFORE THE FIRST PUBLISH, inside --publish pypi only (Andrew 2026-11-06: everything that
                     can be checked before the real publish is checked before it). After both gates, the one
                     verification round and every check a publish needs: the exact gated wheels go to TestPyPI
                     through the release's own publisher (Trusted Publishing, environments testpypi[-core|
                     -nvidia|-amd]; no token); a file TestPyPI already holds with the same sha256 is not
                     uploaded again, the same file name with other bytes FAILS (TestPyPI never takes a name
                     twice: a re-freeze needs the next version). Then, with our project names served by
                     TestPyPI ONLY (a per-project routing index on 127.0.0.1; third-party projects from PyPI):
                     pip resolves `mojolearn`, every `mojolearn[<extra>]`, `mojolearn-core`, `mojolearn-nvidia`
                     and `mojolearn-amd` for each platform tag and Python version the wheels declare, to exactly
                     the expected set at the gated sha256; every file downloaded from TestPyPI hashes to the
                     gated wheel; the macOS wheel installs (hash-pinned) into a fresh venv on this Mac and
                     imports. A file over TestPyPI's upload limit is reported OWED and checked from the local
                     file. Any failure stops here: the real PyPI has seen nothing. Report at
                     <commit12>/testpypi-rehearsal/rehearsal.json (bindings/pypi/release_testpypi_rehearsal.py)
  publish-core-linux }
  publish-nvidia     } bindings/pypi/release_linux_publish.sh ... --preverified|--light-smoke, only
  publish-amd        }   with --publish (--preverified by default); the core first,
  publish-meta-linux }   the vendors next, the Linux mojolearn last; with --publish pypi each
  publish-macos      }   needs a passed testpypi-rehearsal of its exact bytes
  finish-line        HASH ONLY: per published platform, `pip download --no-deps` from the real PyPI, the
                     sha256 compared with the shipped wheel. Nothing installed or run on this Mac; the one
                     install after publication is the published step's, on a GitHub runner
  gate-boxes         ORCHESTRATOR ONLY (MOJOLEARN_ORCHESTRATOR=1; it rents): the boxes the selected box
                     steps (gate-*) still need: the shared NVIDIA pod
                     (tools/nvidia_central.sh up 1, out of stock retried there; lane release-gate synced to
                     the frozen source) and the AMD box: the DigitalOcean droplet (tools/do_amd_steward.sh up 240),
                     else a Hot Aisle 1x MI300X VM (tools/hotaisle_amd.sh up 240: billed from the create, the
                     offering's minimum reservation at least; --amd-provider do|hotaisle|auto), or
                     the live ones adopted; recorded in the state. While a box step is pending the release
                     holds the pod busy (one `nvidia_central.sh sh release-gate` hold, renewed) and renews
                     the droplet's lease (do_amd_steward.sh extend 120 every 85 minutes). --plan says
                     what it would rent and for how long. Never an Apple machine
  gate-nvidia        } THE RELEASE GATE, after linux-pack and before any publish: tools/release_lq_smoke.py
  gate-amd           }   --gate runs tools/gate_smoke_box.py <vendor> <version> ... all ON the held lq box
                         (never the Mac, nothing rented): release-light-v1 completes eleven installed
                         correctness records, 24 autograd entries and the adapter phases against the
                         exact candidate wheels. A 30-minute total ceiling includes setup; timeouts fail.
                         No opponent/performance campaign or native compilation is part of publication.
                         Validated unchanged autograd artifact inputs reuse their original binaries.
                         Reports come home to <version>/<commit12>/gate-<vendor>/<artifact-id>/.
                         The one gate job runs the measurement smoke LAST: the step's verdict is HARD-only
                         and final once the HARD parts are home (identity-admit does not wait for the
                         smoke); a background `release_gate.py await-final` brings the smoke's summary
                         home and boxes-down and record wait for it and record it SOFT. --strict: the
                         step waits for the smoke and a failed smoke stops it.
                         THEN THE VENDOR'S CORE VERIFY COLUMNS on the same held box (NVIDIA: sm_89 and the PTX
                         column sm_80; AMD: gfx942): each library built from the frozen source in the box tree
                         (tools/ops/capi_build.sh), each column's tools/record_identity_column.sh started as soon as
                         its library is built, the results brought home to <commit12>/core-verify/box-<vendor>/.
                         Both vendors at once, each on its own box
  identity-admit     every column (cpu, apple, nvidia, ptx, amd) admissible=yes for this frozen source, then the
                     core's compare of each with the CPU column (python -m mojolearn_capi verify --compare, the
                     columns at once); its record (<commit12>/core-verify/admitted.json, the wheels' sha256 as
                     gated) is what every publish binds. Nothing is repacked: the references are compiled in
  published        after every publish settles, with --publish pypi: ONE CPU job on a free GitHub runner
                     (.github/workflows/published-check.yml running bindings/pypi/release_published_install.py check;
                     Andrew 2026-11-27: no GPU, nothing rented after publication, because the published bytes
                     are hash-identical to the tested candidate and a GPU rerun proves nothing new):
                     every published candidate file downloaded from PyPI by its own platform tags, sha256
                     equal to the candidate's; `pip install mojolearn==<version>`; `import mojolearn`;
                     `python -m mojolearn verify --quick`. Report at <commit12>/published-check/
                     published-report.json. The per-vendor published-apple/-nvidia/-amd steps and the
                     --published-smoke GPU route are removed. No core verify step (DEVICE_LANE_STEPS:
                     identity-cpu, gate-apple, gate-nvidia, gate-amd) runs once a platform is published
  boxes-down         right after the gates (the published step needs no box): every box job's results home first
                     (tools/box_persist.py fetch --tag; none missing, or nothing is taken down), then what
                     gate-boxes rented taken down (nvidia_central.sh down, do_amd_steward.sh down); an
                     adopted box is released, left up
  record             THE RELEASE EVIDENCE SET (tools/release_evidence_set.py): deletes the previous content of the ONE
                     fixed directory bench/results/release_evidence/ and writes this release's evidence there
                     (manifest.json: version, frozen commit, wheel names and sha256, tools, every item's sha256,
                     producing step and the wheel bytes it checked; README.md; SUMMARY.md, the human-readable
                     account), commits it as "Release evidence for
                     <version>", pushes, and tags that commit v<version>. A missing required item fails the step by
                     name. An older release's evidence: `git show v<version>:bench/results/release_evidence/
                     manifest.json`. Waits for both gates and the published step

Nothing is published without `--publish none|testpypi|pypi`; without it both
pipelines stop at their publish step and say so.

THE SPLIT LINUX PACKAGES (bindings/mojolearn/gpu_plugins.py). Linux ships as
four PyPI projects (Andrew 2026-10-20; mojolearn-nvidia-ptx folded back into
mojolearn-nvidia 2026-11-05): mojolearn-core (the Python package, host bindings
and runtime; no vendor requirement), mojolearn-nvidia (native sm_89 and PTX
sm_80 in one wheel) and mojolearn-amd (each requires mojolearn-core at its
version), and mojolearn, a
file-free Linux wheel requiring the core and both vendors. `pip install
mojolearn` installs everything; `pip install mojolearn-nvidia` or
`mojolearn-amd` installs the core and that vendor. THE CORE PUBLISHES FIRST,
then the VENDORS, and the Linux mojolearn LAST (it resolves only
once all of them are on the index). identity-admit's admission of the core
verify columns and both candidate gates hold every publication. Each package is its
own GitHub release and workflow dispatch (the workflow uploads it to its own
PyPI project); column and ledger entries stay keyed to one wheel's sha256
(the plugin's, with the core's recorded beside it). macOS is unchanged: the
one complete `mojolearn` wheel.
"""
if __name__ == "__main__":
    # the command line runs the C library's release (tools/release_capi.py), before any import of the old package's
    # release machinery below (which reads bindings/mojolearn and fails once it is deleted)
    import os as _os
    import sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    import release_capi as _release_capi
    raise SystemExit(_release_capi.main())
import os
import argparse
import ssl as _ssl
# The pixi env's OpenSSL may carry a default CA path from the worktree the env was cloned from (2026-10-12: it
# pointed at a removed ~/mojolearn-wt/af-sym-hist/... and every GitHub call failed CERTIFICATE_VERIFY_FAILED).
# When the interpreter sees no CA bundle, point it at the system one so the release's own urllib calls verify.
if _ssl.get_default_verify_paths().cafile is None and not os.environ.get("SSL_CERT_FILE"):
    for _candidate in ("/private/etc/ssl/cert.pem", "/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt"):
        if os.path.exists(_candidate):
            os.environ["SSL_CERT_FILE"] = _candidate
            break

import contextlib
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def ignore_hangup():
    """A real run survives its terminal closing (2026-11-05, interruption recovery): SIGHUP is ignored by
    the controller and, inherited, by the compiles and uploads it runs in the foreground, whose output it
    keeps teeing into their logs (say() drops what it cannot print). A kill or a reboot still stops it;
    every step then resumes from the state (docs/release/RELEASE_PLAN.md, interruption recovery)."""
    import signal
    try:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    except (ValueError, OSError, AttributeError):   # not the main thread, or no SIGHUP on this platform
        return False
    return True


def release_report_module():
    """tools/release_report.py of THIS tooling tree (docs/release/STATUS_REPORT.md)."""
    sys.path.insert(0, str(ROOT / "tools"))
    import release_report
    return release_report


def release_plan_module():
    """tools/release_plan.py of THIS tooling tree (the decision table is tooling, not the frozen source)."""
    sys.path.insert(0, str(ROOT / "tools"))
    import release_plan
    return release_plan
PUBLISH_CHOICES = ("none", "testpypi", "pypi")
sys.path.insert(0, str(ROOT / "tools"))
import release_ledger  # noqa: E402
import release_reuse  # noqa: E402
from qualify_verifier_wheel import ptx_smoke_device
import release_requirements  # noqa: E402
import release_box_watch  # noqa: E402
import release_tooling  # noqa: E402
import release_verdicts  # noqa: E402
import release_github_build  # noqa: E402
import release_native_checks  # noqa: E402
import runpy
GPU_PACKAGES = runpy.run_path(str(ROOT / "bindings/mojolearn/gpu_plugins.py"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git(*args, check=True):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                          check=check).stdout.strip()


def git_at(root, *args):
    p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


def wheel_commit(path):
    """The source commit a wheel records (mojolearn/identity_columns/COMMIT), or None."""
    try:
        with zipfile.ZipFile(path) as z:
            return z.read("mojolearn/identity_columns/COMMIT").decode().strip()
    except (OSError, KeyError, zipfile.BadZipFile):
        return None


def adapter_gate_module():
    """tools/adapter_gate.py: the installed-wheel framework adapter smoke the gates share."""
    sys.path.insert(0, str(ROOT / "tools"))
    import adapter_gate
    return adapter_gate


def release_gate_module():
    """tools/ops/release_gate.py: the NVIDIA/AMD gate's box job through the supported wrappers (run_gate)."""
    import importlib.util
    module = sys.modules.get("release_gate_ops")
    if module is None:
        spec = importlib.util.spec_from_file_location("release_gate_ops", ROOT / "tools" / "ops" / "release_gate.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules["release_gate_ops"] = module
        spec.loader.exec_module(module)
    return module


def smoke_passed(results, wheel):
    """A light-smoke receipt that is PASSED, expanded, and about THIS wheel."""
    try:
        d = json.loads(Path(results).read_text())
    except (OSError, ValueError):
        return False
    return (d.get("status") == "PASSED" and d.get("scope") == "expanded"
            and d.get("wheel_sha256") == sha256(wheel)
            and d.get("source_commit") == wheel_commit(wheel))


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError, TypeError):
        return None


def write_json(path, doc):
    # a per-process, per-thread temp name and one atomic rename (concurrent controllers; release_reuse)
    release_reuse.atomic_write_text(path, json.dumps(doc, indent=1, sort_keys=True) + "\n")


# ---------------------------------------------------------------- freeze helpers
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:\.\d+)?(?:(?:a|b|rc)\d+)?$")


def set_version(root, version):
    """Write <version> into _version.py and pyproject.toml; return the files changed."""
    changed = []
    for rel, pattern, repl in (
            ("bindings/mojolearn/_version.py", r'^__version__ = "[^"]*"$', f'__version__ = "{version}"'),
            ("bindings/pyproject.toml", r'^version = "[^"]*"$', f'version = "{version}"')):
        path = Path(root) / rel
        text = path.read_text()
        new, n = re.subn(pattern, repl, text, count=1, flags=re.M)
        if n != 1:
            raise SystemExit(f"release: no version line in {rel}")
        if new != text:
            path.write_text(new)
            changed.append(rel)
    return changed


def changelog_date(root, version, text=None):
    """The `published YYYY-MM-DD` date of <version>'s CHANGELOG heading, or None."""
    text = text if text is not None else (Path(root) / "CHANGELOG.md").read_text()
    m = re.search(r"^## " + re.escape(version) + r" \(published (\d{4}-\d{2}-\d{2})\)\s*$", text, re.M)
    return m.group(1) if m else None


def file_at(commit, rel):
    """REL's text at COMMIT (the frozen source), or None."""
    p = subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:{rel}"], capture_output=True, text=True)
    return p.stdout if p.returncode == 0 else None


def release_files():
    """What a version bump edits by hand (CITATION.cff carries no version)."""
    return ["bindings/mojolearn/_version.py", "bindings/pyproject.toml", "CHANGELOG.md"]


def docs_fact_files():
    """The documents `write-docs-facts` rewrites (tools/docs_facts.py DOCS)."""
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import docs_facts
        return list(docs_facts.DOCS)
    finally:
        sys.path.pop(0)


# ---------------------------------------------------------------- Linux build legs
class Leg:
    """One detached build process and where its release-build tree lands."""

    def __init__(self, name, vendor, arch, command, env, release_build, workdir, out_dir):
        self.name, self.vendor, self.arch = name, vendor, arch
        self.command, self.env = command, env
        self.release_build = Path(release_build)
        self.workdir = Path(workdir)
        #: what a relaunch moves aside (the leg refuses an existing output)
        self.out_dir = Path(out_dir)
        self.log = self.workdir / f"{name}.log"
        self.exit_file = self.workdir / f"{name}.exit"
        self.pid_file = self.workdir / f"{name}.pid"
        #: written beside the log at launch: both commits, the overlay, the identities
        self.provenance_file = self.workdir / f"{name}.provenance.json"
        self.provenance = None

    def describe(self):
        env = " ".join(f"{k}={shlex.quote(v)}" for k, v in self.env.items())
        return f"{env} {' '.join(shlex.quote(c) for c in self.command)}"

    def pid(self):
        try:
            return int(self.pid_file.read_text())
        except (OSError, ValueError):
            return None

    def running(self):
        pid = self.pid()
        if pid is None or self.exit_file.exists():
            return False
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def exit_code(self):
        try:
            return int(self.exit_file.read_text().strip())
        except (OSError, ValueError):
            return None

    def proof_ok(self, commit):
        """The leg's build proof: complete, exit 0, this commit, this architecture's set."""
        try:
            proof = json.loads((self.release_build / "build" / "build-provenance.json").read_text())
        except (OSError, ValueError):
            return False
        from staged_native_admission import SCHEMA as STAGED_SCHEMA, complete_native_proof
        admitted = (complete_native_proof(proof) if proof.get("schema") == STAGED_SCHEMA else
                    proof.get("complete") is True and proof.get("build_exit") == 0)
        return (admitted and proof.get("source_commit") == commit
                and (self.release_build / "build" / "sets" / self.vendor / self.arch).is_dir())

    def done(self, commit):
        """Finished and its output checks out, so a (re)launch leaves it alone."""
        return self.exit_code() == 0 and self.proof_ok(commit)


class RemoteLeg(Leg):
    """A measurement build's GitHub leg whose tree stays on GitHub (lane fx-pack-offload, 2026-11-19): its collector
    runs `release_github_build.py run --records-only`, and the candidate's pack job (.github/workflows/
    candidate-pack.yml, tools/release_remote_pack.py) downloads the tree there and runs this file's own
    linux-wait checks, linux-assemble and linux-pack on it. Here the leg is done when its run succeeded and its
    records were collected (release_github_build.records_only_ok)."""

    defines = ""

    def proof_ok(self, commit):
        return release_github_build.records_only_ok(self.out_dir, commit, self.defines)[0]


class ColumnLeg(Leg):
    """One GPU wheel column (tools/release_wheel_smoke.sh), run detached like a
    build leg: its own session, its exit code written last, a failed attempt
    moved aside before a relaunch. `check` says whether its output (a PASSED
    receipt for this wheel, a column with no DIVERGENT cell) is already there,
    whatever the exit file says."""

    def __init__(self, name, vendor, command, workdir, out_dir, check):
        super().__init__(name, vendor, "", command, {}, out_dir, workdir, out_dir)
        self.check = check

    def done(self, commit):
        return bool(self.check())


def verify_leg_tree(release_build, vendor, arch, commit, exit_file=None):
    """(ok, why, proof sha256) for a finished build leg's output: exit 0, a
    complete proof of COMMIT, its set directory, and every binary the proof
    names on disk with the proof's sha256. Read-only."""
    rb = Path(release_build)
    if exit_file is not None:
        try:
            if int(Path(exit_file).read_text().strip()) != 0:
                return False, "it did not exit 0", None
        except (OSError, ValueError):
            return False, "it has no exit code (not finished)", None
    proof_path = rb / "build" / "build-provenance.json"
    proof = read_json(proof_path)
    if not proof:
        return False, f"no build proof at {proof_path}", None
    from staged_native_admission import SCHEMA as STAGED_SCHEMA, complete_native_proof
    admitted = (complete_native_proof(proof) if proof.get("schema") == STAGED_SCHEMA else
                proof.get("complete") is True and proof.get("build_exit") == 0)
    if not admitted or proof.get("source_commit") != commit:
        return False, "its native proof is incomplete, invalid or not of " + commit[:12], None
    if not (rb / "build" / "sets" / vendor / arch).is_dir():
        return False, "no set directory", None
    ext = proof.get("extensions") or {}
    if not ext:
        return False, "its proof names no binary", None
    for name, digest in ext.items():
        parts = Path(name).parts
        if parts[:3] != ("mojolearn", vendor, arch) or ".." in parts:
            return False, f"its proof names {name}, outside {vendor}/{arch}", None
        p = rb / "build" / "sets" / Path(*parts[1:])
        try:
            if sha256(p) != digest:
                return False, f"{name} on disk is not the proof's bytes", None
        except OSError:
            return False, f"{name} is missing", None
    return True, "", sha256(proof_path)


def overlay_verified(prov, out_dir):
    """(ok, why): every file the leg's route overlay carried is, per the box's
    own after-sha256 in <out>/route-overlay.txt, the tooling's bytes."""
    files = ((prov or {}).get("overlay") or {}).get("files") or {}
    if not files:
        return True, ""
    try:
        text = (Path(out_dir) / "route-overlay.txt").read_text()
    except OSError:
        return False, f"no route-overlay.txt in {out_dir} (the overlay was not applied)"
    for rel, row in files.items():
        if f"after {rel} {row['tooling_sha256']}" not in text.splitlines():
            return False, f"{rel} on the box was not the overlaid bytes ({out_dir}/route-overlay.txt)"
    return True, ""


def gate_runner_verified(out_dir, source_commit):
    """(ok, why): the gate runner that wrote <out_dir>/gate-smoke.json is the source commit's own (no
    route-overlay.txt and no route-overlay.json: no overlay, or a report from before the gate overlay existed)
    or the gate runner overlay (tools/ops/release_gate.py GATE_OVERLAY) the box verified: every file its
    manifest names is a GATE_OVERLAY file, its bytes are that file's at the manifest's tooling commit, and the
    box's route-overlay.txt shows those bytes after the overlay (overlay_verified)."""
    out_dir = Path(out_dir)
    doc = read_json(out_dir / "route-overlay.json")
    if not doc:
        if (out_dir / "route-overlay.txt").is_file():
            return False, f"{out_dir}/route-overlay.txt without its route-overlay.json manifest"
        return True, ""
    if doc.get("source_commit") != source_commit:
        return False, "the gate runner overlay was made for another source commit"
    tooling = doc.get("tooling_commit") or ""
    if not re.fullmatch(r"[0-9a-f]{40}", tooling):
        return False, "the gate runner overlay names no tooling commit"
    allowed = release_gate_module().GATE_OVERLAY
    for rel, row in (doc.get("files") or {}).items():
        if rel not in allowed or release_tooling.refused(rel):
            return False, f"the gate runner overlay carries {rel}, not a gate runner file"
        if release_tooling.sha(release_tooling.blob(ROOT, tooling, rel)) != row.get("tooling_sha256"):
            return False, f"the gate runner overlay's {rel} is not its bytes at {tooling[:12]}"
    return overlay_verified(dict(overlay=doc), out_dir)


def leg_layout(legs_dir, backend, name):
    """(release_build, out_dir) of a leg named `vendor-arch` on a backend."""
    legs_dir = Path(legs_dir)
    if backend in ("cpu-box", "github"):
        out = legs_dir / name
        return out / name / "release-build", out
    if name.startswith("cuda-"):
        out = legs_dir / name
        return out / "remote" / "release-build", out
    return legs_dir / name / "release-build", legs_dir / name


def leg_common_env(ctx):
    """What every Linux build leg is told about the source and the tooling:
    the source checkout its inventory is compared with, and the route overlay
    (Release.leg_env). A bare context carries none."""
    fn = getattr(ctx, "leg_env", None)
    return fn() if callable(fn) else {}


def gpu_legs(ctx):
    """THE DEFAULT ROUTE: two RunPod NVIDIA legs and one DigitalOcean MI325X leg,
    exactly docs/RELEASE_CHECKLIST.md section 2's commands, output directories
    pinned under the release directory so this script can find them. The AMD
    leg does not wait for NVIDIA: its core-host probe is skipped and
    pack_wheel.py compares every host binding across the legs (linux-wait
    names a mismatch first)."""
    legs_dir = ctx.rel / "legs"
    runpod = dict(MOJOLEARN_RUNPOD_KEY_FILE=os.path.expanduser(
        os.environ.get("MOJOLEARN_RUNPOD_KEY_FILE", "~/.mojolearn_runpod_key")),
        MOJOLEARN_NVIDIA_CAMPAIGN="7")
    common = leg_common_env(ctx)
    legs = []
    for arch, gpu in ((a, NVIDIA_WALK[a][0]) for a in ("sm_90a", "sm_89")):
        rb, out = leg_layout(legs_dir, "gpu-legs", f"cuda-{arch}")
        legs.append(Leg(f"cuda-{arch}", "cuda", arch,
                        ["sh", "tools/gemm_remote_leg.sh", "nvidia", "--payload", "mamba",
                         "--source-ref", ctx.commit, "--gpu", gpu, "--allow-concurrent", "--rent",
                         "--segment-lease", "120", "--dollar-cap", "15"],
                        dict(runpod, MOJOLEARN_GPU_ARCHS=arch, MOJOLEARN_GEMM_LEG_OUT=str(out), **common),
                        rb, legs_dir, out))
    # THE PTX SLOT needs no GPU to build (Andrew 2026-10-10: PTX is a normal target; no
    # flag): its leg is the CPU box route, like cpu_legs, with the same set layout.
    rb, out = leg_layout(legs_dir, "cpu-box", "cuda-sm_80")
    legs.append(Leg("cuda-sm_80", "cuda", "sm_80",
                    ["bash", "tools/release_linux_build.sh", ctx.commit, "--rent", "--archs", "sm_80",
                     *cpu_box_pod(ctx), "--out", str(out)],
                    {}, rb, legs_dir, out))
    route, why = amd_build_route(ctx)
    if route == "cpu-box":
        rb, out = leg_layout(legs_dir, "cpu-box", "hip-gfx942")
        command = ["bash", "tools/release_linux_build.sh", ctx.commit, "--rent", "--archs", "gfx942",
                   *cpu_box_pod(ctx, amd_small=True), "--out", str(out)]
        leg = Leg("hip-gfx942", "hip", "gfx942", command, {}, rb, legs_dir, out)
    else:
        command, env = amd_leg_command(ctx, legs_dir)
        rb, out = leg_layout(legs_dir, "gpu-legs", "hip-gfx942")
        leg = Leg("hip-gfx942", "hip", "gfx942", command, env, rb, legs_dir, out)
    leg.provider, leg.provider_reason = route, why
    legs.append(leg)
    return legs


# ---------------------------------------------------------------- the AMD build route
#: Where the AMD (hip gfx942) build leg rents. do: tools/do_release061_leg.sh on
#: a DigitalOcean MI325X, the route every release through 0.8.18 used.
#: auto: do (the DigitalOcean leg itself refuses a rental while a GPU droplet
#: is live on the account). The Hot Aisle route (tools/hotaisle_release_leg.sh,
#: its auto fallback and the walk to it on a live-droplet refusal) was removed
#: 2026-11-18 by lane fx-dead-small: AMD is the DigitalOcean MI300X only
#: (AGENTS.md "Boxes"); recoverable at 7c1aad6561.
#: cpu-box: tools/release_linux_build.sh --archs gfx942 on a RunPod CPU pod,
#: the opt-in CPU route for the AMD set alone (2026-09-26, 0.8.23:
#: DigitalOcean was unavailable). gfx942 is
#: compiled ahead of time from --target-accelerator, so no AMD GPU is needed to
#: build it; the AMD column still runs the wheel on a real MI300X. Never auto.
AMD_BUILD_PROVIDERS = ("auto", "do", "cpu-box")


def amd_build_want(args):
    # MOJOLEARN_AMD_PROVIDER=hotaisle names the gate's AMD box (Release.amd_box_providers); the build leg compiles
    # gfx942 ahead of time and has no Hot Aisle route, so it stays auto (lane hotaisle-restore-1, 2026-12-01)
    env = os.environ.get("MOJOLEARN_AMD_PROVIDER")
    return getattr(args, "amd_build_provider", None) or (env if env != "hotaisle" else None) or "auto"


def amd_build_route(ctx):
    """(route, why): the provider the AMD build leg rents from, decided once per run."""
    cached = getattr(ctx, "_amd_route", None)
    if cached:
        return cached
    want = amd_build_want(ctx.args)
    if want not in AMD_BUILD_PROVIDERS:
        raise StepFailed(f"the AMD build provider must be one of {', '.join(AMD_BUILD_PROVIDERS)}, not {want!r}")
    # auto is DigitalOcean: its only alternative, the Hot Aisle route, is gone
    # (2026-11-18), so the droplet probe that chose between them went with it.
    route = (want, f"pinned ({want})") if want != "auto" else ("do", "auto")
    ctx._amd_route = route
    ctx.say(f"  AMD build leg: {route[0]} ({route[1]})")
    return route


def amd_leg_command(ctx, legs_dir):
    """The AMD build leg's command and environment (the DigitalOcean leg)."""
    token = os.path.expanduser(os.environ.get("MOJOLEARN_DO_TOKEN_FILE", "~/.mojolearn_do_token"))
    cmd = ["bash", "tools/do_release061_leg.sh", ctx.commit, token, "--rent"]
    env = dict(MOJOLEARN_RELEASE_UBUNTU22="1", MOJOLEARN_RELEASE_RESULTS_ROOT=str(legs_dir))
    if ctx.args.amd_expect_from:
        cmd += ["--expect-from", ctx.args.amd_expect_from]
    env.update(leg_common_env(ctx))
    return cmd, env


#: RunPod stock comes and goes by GPU type. A leg or a smoke whose create is
#: answered "no instances currently available" walks to the next type of the
#: same architecture (0.8.16, 2026-09-23: the L40S leg failed twice on stock
#: and the RTX 4090 smoke once, each stopping the release).
NVIDIA_WALK = {
    "sm_90a": ["NVIDIA H100 80GB HBM3", "NVIDIA H100 NVL", "NVIDIA H100 PCIe", "NVIDIA H200"],
    "sm_89": ["NVIDIA L40S", "NVIDIA L40", "NVIDIA RTX 6000 Ada Generation", "NVIDIA GeForce RTX 4090"],
}
#: The NVIDIA column needs any NVIDIA GPU (it tests the wheel's set for the
#: GPU it lands on); the H100 and H200 close the walk when no sm_89 box has
#: stock (0.8.19: none did for hours).
SMOKE_WALK = ["NVIDIA GeForce RTX 4090", "NVIDIA L40S", "NVIDIA L40", "NVIDIA RTX 6000 Ada Generation",
              "NVIDIA H100 80GB HBM3", "NVIDIA H200"]
NO_STOCK = "no instances currently available"
#: RunPod create failures that say nothing about our request, so the walk
#: tries the next GPU type (0.8.19: "Something went wrong" ended the sm_89
#: walk one type short of the RTX 4090).
CREATE_TRANSIENT = ("no longer any instances available", "Something went wrong",
                    "Please try again later")


def no_stock(log, *dirs):
    """Whether RunPod answered the create with no stock. The leg's log carries
    only "create returned HTTP 500"; RunPod's words are in the
    create_response.json it keeps in its output directory (0.8.19,
    2026-09-25: both NVIDIA legs failed on stock and never walked)."""
    texts = [log] + [p for d in dirs if d for p in Path(d).glob("**/create_response.json")]
    for t in texts:
        try:
            text = Path(t).read_text(errors="replace")
            if NO_STOCK in text or any(phrase in text for phrase in CREATE_TRANSIENT):
                return True
        except OSError:
            pass
    return False


#: Build routes by name. A route returns the Leg list for ctx; launch, wait,
#: pack and resume are route-independent. The GPU legs are the default (the
#: release builds on the GPUs it ships for); the CPU pods are opt-in by name.
#: RunPod CPU flavors a release build pod may land on, 32 vCPU each: general
#: purpose (4 GiB per vCPU) then memory optimized (8). 0.8.19's first CPU
#: launch found neither general-purpose flavor in stock; compute optimized
#: (2 GiB per vCPU) is left out, too little memory for 16 compile jobs.
CPU_BOX_FLAVORS = "cpu5g,cpu3g,cpu5m,cpu3m"
#: THE MERGED LAYOUT'S POD (2026-10-21): one merged compile per tier, measured on
#: the DO MI325X 2026-10-20 at up to 46.4 GB (identical + byte LM; fast 36.6,
#: host 6.9), so a merged set builds one file at a time under a 64 GiB cap on a
#: memory-optimized pod of >= 64 GB: 16 vCPU at RunPod's >= 4 GB per vCPU.
#: tools/release_linux_build.sh has the same defaults (a test holds them equal).
CPU_BOX_MERGED_FLAVORS = "cpu5m,cpu3m"
CPU_BOX_MERGED_VCPU = 32
#: Units at once on the pod: `auto` = tools/build_sizing.py there (every usable core at ONE compiler thread per
#: unit, bounded by the merged group's recorded 13 GiB peak; Andrew 2026-12-06). Was 8 units of two threads.
CPU_BOX_MERGED_JOBS = "auto"


def source_layout_env():
    """The environment the cpu-box route decides the layout under: this
    process's MOJOLEARN_MERGED_BINDINGS (release_linux_build.sh passes it on
    to the box when set)."""
    return {k: v for k, v in os.environ.items() if k == "MOJOLEARN_MERGED_BINDINGS"}


def linux_merged(ctx):
    """Whether the source commit's Linux sets build the merged layout on the
    cpu-box route (a Release caches it; a bare context reads the commit)."""
    known = getattr(ctx, "linux_merged", None)
    if isinstance(known, bool):
        return known
    return release_github_build.commit_merged(ctx.commit, source_layout_env())


def cpu_box_pod(ctx, amd_small=False):
    """tools/release_linux_build.sh's pod options for one set: the merged
    layout's memory pod, else the per-binding flavors (32 vCPU; amd_small: the
    gpu-legs route's 16-vCPU gfx942 pod, compute flavors allowed)."""
    if linux_merged(ctx):
        # ALL CORES (HARD RULE 2026-11-05; 2026-12-03): 32 vCPU memory pods (256 GiB on cpu5m) run
        # CPU_BOX_MERGED_JOBS merged compiles at once (auto: sized on the pod from its cores and the 13 GiB recorded
        # merged peak, tools/build_sizing.py --layout merged; tools/release_github_build.py UNIT_PEAK_GIB), the longest
        # lease runpod_cpu_leg allows; the binding cache resumes a leg the lease cuts.
        return ["--vcpu", str(CPU_BOX_MERGED_VCPU), "--flavors", CPU_BOX_MERGED_FLAVORS,
                "--jobs", str(CPU_BOX_MERGED_JOBS), "--lease", "180"]
    if amd_small:
        # 16 vCPU: one set, 8 builds at a time; RunPod had no 32-vCPU CPU pod
        # when this route was first used (0.8.23), and smaller pods stock more.
        # Compute-optimized flavors too (2 GiB/vCPU = 32 GiB): one gfx942 set
        # peaked at 11.6 GiB (0.8.23's leg), so they fit, and they widen stock.
        return ["--vcpu", "16", "--flavors", CPU_BOX_FLAVORS + ",cpu5c,cpu3c"]
    return ["--flavors", CPU_BOX_FLAVORS]


def default_build_backend(commit):
    """`github` for either binding layout (Andrew 2026-10-26: compiling never
    uses paid rentals; GitHub's free runners build programmatically). The
    merged layout builds there one compile per shard job with swap sized from
    its recorded peak (tools/release_github_build.py UNIT_PEAK_GIB); `cpu-box`
    stays selectable by name. COMMIT is kept for callers and the record."""
    return "github"


#: The Linux build legs are one per set of release_reuse.LINUX_SETS, read at call time: native sm_89, the
#: PTX slot sm_80 and gfx942 for a release; a measurement build's --targets scopes it (scope_linux_sets).
#: sm_90a out for 0.8.37 (gpu_plugins.py). Andrew 2026-10-10: PTX is a normal target; no flag. The PTX leg
#: builds through the same route as any arch (release061_remote_build.sh gives cuda/sm_80 the ptx code
#: format); it needs no GPU.


def cpu_legs(ctx):
    """THE RENTED CPU ROUTE, opt-in by name (--build-backend cpu-box; until
    2026-10-26 the merged layout's default, before the GitHub route built one
    merged compile per job). The Linux sets compile on
    RunPod CPU pods, one pod per set, all three at once, with no GPU present
    (tools/release_linux_build.sh --archs <one>: Mojo compiles each set ahead
    of time from --target-accelerator alone). CPU pods do not wait on GPU
    stock. Proven at d181d9792 (0.8.14): cuda/sm_90a and cuda/sm_89 132 of 132
    binaries byte-identical to the GPU-box builds; gfx942 codegen varies run to
    run on ANY box, so the binding cache freezes it either way. Identity is
    still read back on the silicon: the NVIDIA and AMD wheel columns run the
    built wheel on real GPUs before anything publishes. The route overlays its
    own files from this checkout (its route.txt), so it takes no route overlay.
    The pod follows the layout (cpu_box_pod)."""
    legs_dir = ctx.rel / "legs"
    legs = []
    pod = cpu_box_pod(ctx)
    for vendor, arch in release_reuse.LINUX_SETS:
        name = f"{vendor}-{arch}"
        rb, out = leg_layout(legs_dir, "cpu-box", name)
        legs.append(Leg(name, vendor, arch,
                        ["bash", "tools/release_linux_build.sh", ctx.commit, "--rent", "--archs", arch,
                         *pod, "--out", str(out)],
                        {}, rb, legs_dir, out))
    return legs


def github_legs(ctx):
    """THE DEFAULT ROUTE FOR EITHER LAYOUT (--build-backend github, 2026-09-27;
    the merged layout since 2026-10-26, default_build_backend): the Linux sets
    compile on GitHub's free ubuntu-24.04 runners, no rental. Each leg is
    tools/release_github_build.py run: it mints the binding-cache URL map with
    this Mac's R2 credentials, dispatches .github/workflows/release-linux-build.yml
    for the frozen commit (each set split across shard jobs, then one assemble
    job running the CPU box's unchanged route in its pinned image), polls the
    run, downloads the set into the cpu-box layout and verifies it against its
    proof; a failure names the job. The route overlays its own files from the
    pushed tooling commit (its GHA/assemble/overlay.txt), so it takes no route
    overlay, like cpu-box."""
    legs_dir = ctx.rel / "legs"
    legs = []
    for vendor, arch in release_reuse.LINUX_SETS:
        name = f"{vendor}-{arch}"
        rb, out = leg_layout(legs_dir, "github", name)
        defines = candidate_defines(ctx)
        ref = getattr(getattr(ctx, "args", None), "candidate_ref", "") or ""
        # the tooling sha the measurement build recorded at its first launch (release_candidate.py): a resume
        # runs from a moved ref that still holds it (release_github_build.tooling_ref)
        tooling = getattr(getattr(ctx, "args", None), "candidate_tooling_sha", "") or ""
        # a B arm against its base build: the units whose bytes are the base's get no shard job
        # (release_reuse.unit_plan; the assemble job takes them from the binding cache)
        plan = ctx.plan() if defines and callable(getattr(ctx, "plan", None)) else None
        skip = release_reuse.skip_units(plan, vendor, arch) if plan else []
        # A MEASUREMENT BUILD'S A SET (lane build-reuse-1, 2026-11-26; tools/group_reuse.py): a merged group whose
        # key, predicted from the newest earlier leg of the arch under this work root, is in R2 gets no shard job;
        # the assemble job places it by its real key or compiles it. A release and a B arm dispatch as before.
        predict = []
        # (the candidate passes --source-checkout, its detached worktree of the commit; the pack runner launches no leg)
        if (getattr(getattr(ctx, "args", None), "candidate_version", "") and not defines
                and candidate_pack(ctx) != "here" and callable(getattr(ctx, "source_checkout", None))):
            predict = ["--predict-skips", "--source-tree", str(ctx.source_checkout(create=False)),
                       "--records-root", str(ctx.base.parent)]
            # THE HOST GROUPS ONCE PER BUILD: their keys name no target, so a leg that does not own them takes the
            # owner leg's archives (release_github_build.py --host-groups-from) when the owner leg runs in this build
            import release_github_build
            owner = ("cuda", release_github_build.HOST_GROUPS_OWNER)
            launched = (ctx.plan() or {}).get("legs") if callable(getattr(ctx, "plan", None)) else None
            # EVERY non-owner leg, the hip legs included (2026-11-28, build rounds 3 and 6). The hip leg compiled its
            # own until now because it "once compiled other bytes under the same host key" (2026-11-05); that is the
            # reason to borrow, not to compile: host codegen is not reproducible between runners under one key
            # (3cb2d78192: 27 of 27 host keys equal on cuda-sm_89 and hip-gfx942, same image, compiler, packages and
            # host identities, 26 outputs equal, _mojolearn_native_x_decomp_host.so not), the hip leg's own host
            # bytes are never promoted (release_github_build.promote) and never packed (the core wheel carries the
            # owner's host once), and a second compile of them only made linux-wait compose a mismatch.
            if ((vendor, arch) != owner and owner in release_reuse.LINUX_SETS
                    and (launched is None or f"{owner[0]}-{owner[1]}" in launched)):
                predict += ["--host-groups-from", str(leg_layout(legs_dir, "github", f"{owner[0]}-{owner[1]}")[1])]
        # a measurement build packed on GitHub (candidate_pack "github"): the collector takes the records only
        remote = candidate_pack(ctx) == "github"
        leg = (RemoteLeg if remote else Leg)(
            name, vendor, arch,
            ["python3", "tools/release_github_build.py", "run", "--commit", ctx.commit,
             "--arch", arch, "--out", str(out)] + (["--defines", defines] if defines else [])
            + (["--skip-units", " ".join(skip)] if skip else []) + predict
            + (["--ref", ref] if ref else []) + (["--tooling-sha", tooling] if tooling else [])
            + (["--records-only"] if remote else []),
            {}, rb, legs_dir, out)
        if remote:
            leg.defines = defines
        legs.append(leg)
    return legs


#: The default is "github" (default_build_backend; 2026-09-27: GitHub's free runners
#: build, proven byte-identical to 0.8.24 on all three sets; 2026-10-26: the merged
#: layout too, one compile per shard job with swap); "cpu-box" and "gpu-legs" are
#: opt-in by name.
BUILD_BACKENDS = {"cpu-box": cpu_legs, "github": github_legs, "gpu-legs": gpu_legs}
#: Where macos-build compiles the Apple wheel (--macos-build-backend): "github" (tools/apple_github_build.py on GitHub's
#: free standard macOS runners, the default since lane mac-speed-1, 2026-11-27) or "laptop" (this Mac).
MACOS_BUILD_BACKENDS = ("github", "laptop")
#: Routes that overlay their own box-side files and take no route overlay.
SELF_OVERLAID = ("cpu-box", "github")
#: Routes whose linux-builds step rents a box: there linux-builds waits for the free cross-compile
#: (Release.__init__); on `github` the two compile at once (STEP_TABLE, 2026-11-07).
RENTED_BUILD_BACKENDS = ("cpu-box", "gpu-legs")
#: BUILD FAILED lines per failed leg in linux-wait's stop message (the rest stay in the leg's records)
LEG_FAILURES_IN_STOP = 8


def scoped_sets():
    """["vendor/arch", ...] of a measurement build scoped by --targets (release_reuse.scope_linux_sets); None
    when every set is built (a release, or a candidate of every target), so a release's plan.json is unchanged."""
    if release_reuse.LINUX_SETS == release_reuse.ALL_LINUX_SETS:
        return None
    return [f"{v}/{a}" for v, a in release_reuse.LINUX_SETS]


def candidate_defines(ctx):
    """The measurement build's defines (tools/release.py candidate --defines; MOJOLEARN_BUILD_DEFINES spelling),
    empty for a release."""
    return getattr(getattr(ctx, "args", None), "candidate_defines", "") or ""


def candidate_pack(ctx):
    """Where a measurement build's linux-wait checks, linux-assemble and linux-pack run (lane fx-pack-offload,
    2026-11-19): "github" on the Mac that launched it (the legs' trees stay on GitHub and the pack job
    .github/workflows/candidate-pack.yml runs those steps; linux-pack downloads linux/final), "here" on that pack
    job's runner (tools/release_remote_pack.py runner), "" for a release and a measurement build packed locally
    (`release.py candidate --pack local`)."""
    if not getattr(getattr(ctx, "args", None), "candidate_version", ""):
        return ""
    return getattr(getattr(ctx, "args", None), "candidate_pack", "") or ""


def candidate_timed(ctx):
    """The arches a B arm is timed on (tools/release.py candidate --timed-on, release_reuse.apply_defines TIMED
    SETS), comma-joined and sorted; empty for a release, an A set, or an arm timed on every set it builds."""
    raw = getattr(getattr(ctx, "args", None), "candidate_timed", "") or ""
    return ",".join(sorted(a.strip() for a in raw.split(",") if a.strip()))


def linux_legs(ctx):
    """The legs the reuse plan says to launch: only the sets with a binding
    to BUILD (plus the cheapest leg when only a host binding or the runtime
    needs one). Every leg of the backend when there is no plan."""
    legs = BUILD_BACKENDS[ctx.args.build_backend](ctx)
    plan = ctx.plan()
    if plan is None:
        return legs
    return [l for l in legs if l.name in plan["legs"]]


def launch_detached(ctx, legs):
    """THE ONE LAUNCH POINT for the Linux builds and the GPU columns. Every leg
    is launched at once, with no stagger (2026-09-25: a release is
    parallel only). Each runs detached (its own session, so this script can
    exit or be interrupted without killing a paid rental) and writes its exit
    code last. A leg that is running is left alone, a leg whose output checks
    out is not rerun, and a leg that finished but failed is moved aside (never
    deleted) and relaunched. The leg's provenance (both commits, the route
    overlay, the identities it was asked for) is written beside its log."""
    started = 0
    for leg in legs:
        if leg.running():
            ctx.say(f"  {leg.name}: already running (pid {leg.pid()}), log {leg.log}")
            continue
        if leg.done(ctx.commit):
            ctx.say(f"  {leg.name}: already done")
            continue
        compile_requirements = None
        if type(leg) is Leg and callable(getattr(ctx, "begin_compile_requirements", None)) and ledger_on(ctx):
            compile_requirements = ctx.begin_compile_requirements(leg)
        attach = github_attach_run(ctx, leg) if compile_requirements is None else None
        leg.workdir.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        for p in (leg.log, leg.exit_file, leg.pid_file, leg.provenance_file):
            if p.exists():
                p.rename(p.with_name(p.name + f".failed-{stamp}"))
        out = leg.out_dir
        if out.exists():
            out.rename(out.with_name(out.name + f".failed-{stamp}"))
            ctx.say(f"  {leg.name}: previous attempt moved aside to {out.name}.failed-{stamp}")
        if attach:
            carry_github_records(out.with_name(out.name + f".failed-{stamp}") / "GHA", out / "GHA")
            command = list(leg.command)
            if "--run-id" in command:
                del command[command.index("--run-id"):command.index("--run-id") + 2]
            leg.command = command + ["--run-id", str(attach)]
            ctx.say(f"  {leg.name}: collecting the succeeded GitHub run {attach} (--run-id; no new dispatch)")
        prov = leg.provenance
        # a RemoteLeg (--pack github) records its launch provenance too: a B arm finds its base's PTX proof through
        # legs/<leg>.provenance.json (release_reuse._ptx_leg_docs). Without it (2026-11-19, `type(leg) is Leg`) every
        # arm on a GitHub-packed base lost the proof, refused the published PTX set and launched an sm_80 leg
        # despite --timed-on sm_89.
        if prov is None and type(leg) in (Leg, RemoteLeg) and callable(getattr(ctx, "leg_provenance", None)):
            prov = ctx.leg_provenance(leg)
        if compile_requirements is not None:
            prov = dict(prov or {}, compile_requirements=compile_requirements)
        if prov is not None:
            write_json(leg.provenance_file, dict(prov, command=[str(c) for c in leg.command], launched_at=now()))
        wrapped = (f"{' '.join(shlex.quote(c) for c in leg.command)} > {shlex.quote(str(leg.log))} 2>&1; "
                   f"echo $? > {shlex.quote(str(leg.exit_file))}")
        proc = ctx.spawn(["sh", "-c", wrapped], dict(os.environ, **leg.env))
        leg.pid_file.write_text(str(proc))
        ctx.say(f"  {leg.name}: launched pid {proc}, log {leg.log}")
        started += 1
    return started


#: the GitHub records an attached collector keeps from the attempt that dispatched its run
GITHUB_RECORDS = ("dispatch-intent.json", "dispatch.json", "run-id.json")
#: relaunches per leg of a collector whose run succeeded and whose download did not (DOWNLOAD_PENDING_EXIT)
DOWNLOAD_PENDING_RELAUNCHES = 3


def github_attach_run(ctx, leg):
    """The GitHub run a relaunched collector of LEG attaches to (--run-id) instead of dispatching a new one: the
    run its command already names, else the run its last attempt's GHA/run-id.json names when that run built this
    commit with these defines and concluded success (release_github_build.succeeded_run). None for any other leg.
    2026-11-13: collectors killed by GitHub's quota refusals left succeeded runs; their reruns dispatched anew."""
    # RemoteLeg too (--pack github): its records-only collector attaches the same way (2026-11-19: `type(leg) is
    # not Leg` re-dispatched a whole GitHub build for a remote leg whose collector died after its run succeeded)
    if type(leg) not in (Leg, RemoteLeg) or not any("release_github_build.py" in str(c) for c in leg.command or []):
        return None
    if "--run-id" in leg.command:
        return leg.command[leg.command.index("--run-id") + 1]
    if getattr(ctx, "dry", False) or not (leg.out_dir / "GHA" / "run-id.json").is_file():
        return None
    return release_github_build.succeeded_run(leg.out_dir / "GHA", ctx.commit, candidate_defines(ctx))


def carry_github_records(src, dest):
    """Copy the dispatch and run records of a moved-aside attempt into the attached attempt's GHA directory (its
    collector drops the dispatch's R2 objects after it collects the run)."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in GITHUB_RECORDS:
        if (src / name).is_file():
            shutil.copy2(src / name, dest / name)


def host_digest_mismatches(legs):
    """{binding: {leg: sha256}} for every host binding whose bytes differ across
    legs, or that a leg lacks. pack_wheel.py refuses the same thing; this names
    the leg before the packer does."""
    table = {}
    for leg in legs:
        host = leg.release_build / "build" / "sets" / leg.vendor / leg.arch / "host"
        for so in sorted(host.glob("*.so")):
            table.setdefault(so.name, {})[leg.name] = sha256(so)
    return {name: row for name, row in table.items()
            if len(row) != len(legs) or len(set(row.values())) != 1}


#: Where linux-wait writes a retained host composition (under the release dir).
HOST_COMPOSITION_DIR = "host-composition"


def host_owner_leg():
    """The leg that owns the merged CPU host bindings (release_reuse.HOST_LEG)."""
    return "%s-%s" % release_reuse.HOST_LEG


def compose_host_mismatch(legs, mismatch, source_root, out_dir):
    """THE HOST OWNER RULE FOR A HOST BYTE MISMATCH (0.8.63): the Mojo compiler's
    host output can differ by build machine CPU with identical recorded inputs
    (MOJOLEARN_LINUX_CPU=x86-64-v3 on every leg; the Modular ask is in
    docs/MODULAR_ASKS.md). Cause found 2026-11-13: --target-features defaulted
    to the build machine's; every pin now names them (bindings/merged_build.sh).
    Delete this composition once a candidate shows equal host bytes across runners. Instead of stopping, every set ships the owner leg's
    retained host bytes through tools/release_host_composition.py, a witnessed
    packaging choice that leaves every original proof untouched.

    Strict: the owner leg must be one of `legs`; every mismatching file must be a
    planned merged host file present on every leg; every leg's proof, capture,
    cache witness, source closure, compiler, flags, index and runtime libraries
    must agree (release_host_composition.validate_document); device artifacts must
    still match each leg's own proof. Returns the record linux-wait keeps in the
    release state; raises StepFailed otherwise."""
    import release_host_composition as hc
    owner = host_owner_leg()
    by = {l.name: l for l in legs}
    if owner not in by:
        raise StepFailed(f"host bindings differ and the host owner leg {owner} is not among the built legs "
                         f"({', '.join(sorted(by)) or 'none'}); nothing to compose from")
    planned = set(hc.host_files())
    stray = sorted(set(mismatch) - planned)
    if stray:
        raise StepFailed("differing files under host/ are not planned merged host bindings: " + ", ".join(stray))
    absent = {n: sorted(set(by) - set(row)) for n, row in mismatch.items() if set(row) != set(by)}
    if absent:
        raise StepFailed("host bindings missing on a leg (a composition only replaces bytes, never fills gaps): "
                         + "; ".join(f"{n}: {', '.join(m)}" for n, m in sorted(absent.items())))
    owner_leg = by[owner]
    selected = f"{owner_leg.vendor}/{owner_leg.arch}"
    roots = [l.release_build / "build" for l in legs]
    compiler = (read_json(owner_leg.release_build / "build" / "compile-inputs.json") or {}).get("compiler_sha256")
    out_dir = Path(out_dir)
    receipt = out_dir / "host-composition.json"
    try:
        if out_dir.exists():
            # A rerun: the retained composition must still be this one, over these legs.
            doc = read_json(receipt)
            if not doc:
                raise ValueError(f"{out_dir} exists without a readable host-composition.json; inspect and remove it")
            hc.validate_document(doc)
            if (doc.get("selected_leg") != selected or doc.get("expected_compiler_sha256") != compiler
                    or sorted(s["proof"]["sha256"] for s in doc["sources"])
                    != sorted(sha256(r / "build-provenance.json") for r in roots)):
                raise ValueError(f"{receipt} composes other legs, compiler or owner; inspect and remove {out_dir}")
            sets = {s["leg"]: out_dir / "sets" / s["leg"] for s in doc["sources"]}
            hc.validate_assembly(doc, sets, [r / "build-provenance.json" for r in roots], source_root)
        else:
            doc = hc.prepare([str(r) for r in roots], selected, compiler, out_dir, source_root)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise StepFailed(f"host bindings differ and the retained host composition from {owner} is refused: {exc}")
    why = ("bytes differ with identical recorded source closure, compiler, flags and cache inputs on every leg "
           "(build-machine-dependent host codegen); the host owner leg's retained bytes ship in every set")
    # WHERE EACH LEG'S BYTES CAME FROM (2026-12-04): every leg's binding-cache record of the file (key, outcome:
    # its own compile, a shard's archive it restored, or an earlier commit's cache entry, and the commit that
    # compiled it), so the receipt names the owner bytes' origin and no pick is silent
    cache = {s["leg"].replace("/", "-"): hc.decoded(s["proof"]).get("bincache") or {} for s in doc["sources"]}

    def origin(leg, name):
        row = cache.get(leg, {}).get("mojolearn/" + leg.replace("-", "/", 1) + "/host/" + name) or {}
        return {k: row.get(k) for k in ("key", "outcome", "compiled_from_commit")}
    return dict(receipt=str(receipt), receipt_sha256=sha256(receipt), sets=str(out_dir / "sets"),
                selected_leg=selected, owner=owner, host_contract_sha256=doc["host_contract_sha256"],
                taken={n: dict(from_leg=owner, sha256=row[owner], legs=dict(sorted(row.items())),
                               cache_key=origin(owner, n)["key"],
                               compiled_from_commit=origin(owner, n)["compiled_from_commit"],
                               origins={leg: origin(leg, n) for leg in sorted(row)})
                       for n, row in sorted(mismatch.items())},
                why=why, at=now())


# ---------------------------------------------------------------- the pipelines
#: (step, pipeline, needs, resource). A step runs once every step it NEEDS is
#: done; a failed or blocked need blocks it. Steps sharing a RESOURCE run one
#: at a time ("mac": the Mac's cores and its one Metal GPU; the order of
#: STEPS decides who goes first). Everything else runs at once.
#: THE LINUX PIPELINE IS ONE PER PACKAGE (mojolearn, mojolearn-nvidia,
#: mojolearn-amd; the only Linux layout since 0.8.22, the combined wheel is
#: gone). Every publish shares the "dispatch" resource, so two workflow
#: dispatches never race for `gh run list`'s newest run.
STEP_TABLE = [
    # BOX STOCK FIRST (lane release-family-1, 2026-11-28): before anything is built or rented, every GPU the selected
    # box steps rent is in stock (step_box_stock). 0.9.0 found no MI300X 80 minutes in, after renting the L40S.
    ("box-stock", "common", [], None),
    ("freeze-version", "common", ["box-stock"], None),
    ("freeze-changelog", "common", ["freeze-version"], None),
    ("freeze-docs-facts", "common", ["freeze-changelog"], None),
    ("freeze-commit", "common", ["freeze-docs-facts"], None),
    ("rehearsal", "common", ["freeze-commit"], None),
    ("reuse-plan", "common", ["rehearsal"], None),
    # THE READINESS ANALYSIS IS ITS OWN STEP, OFF THE LINUX LEGS' CRITICAL PATH (lane post-readiness-off-mac,
    # 2026-11-07). 0.8.66 run e: linux-builds ran self.readiness_manifest() (the frozen dependency analysis, on
    # this Mac) before dispatching a single GitHub leg, while macos-build held 4 compiles, 16 GB and 5.6 GB of
    # swap (4.2 M pageouts): the analysis sat at ~10 % CPU for 35+ min and the legs were dispatched at 14:35, 97
    # min after a 12:58 start (cross-compile passed at +35 min; linux-builds took 3826.7 s) while GitHub's
    # runners idled. Now it runs right after freeze-commit, beside cross-compile (GitHub) and before the Mac
    # build: linux-builds and macos-build both NEED it, so the analysis has the Mac's every core to itself and
    # linux-builds dispatches from its cache as soon as reuse-plan and readiness are done (beside cross-compile).
    ("readiness", "common", ["freeze-commit"], None),
    ("cross-compile", "core-linux", ["freeze-commit"], None),
    # THE CROSS-COMPILE ONLY GATES A RENTAL (lane xcc-retire-1, 2026-11-27; before: lane post-cross-compile-redundant,
    # 2026-11-07, ran it beside the builds). On the default `github` backend linux-builds compiles the same changed
    # sources for the same targets (sm_89, sm_80, gfx942) and tiers with the same tier and column defines, on the same
    # free runners, so cross-compile compiled every changed binding a second time and took runner slots from the legs.
    # What it gave alone the legs now give: a failed build named by binding, tier and arch with its first compiler
    # error lines (release_github_build.build_failures, in the leg's failure line and linux-wait's stop message) and
    # STALLED after 240 s of flat compiler CPU and no output (tools/compile_watch.py, the check's own rule, in
    # bindings/linux/binding_timeout.sh). So on `github` it is not run (step_cross_compile writes a NOT-RUN receipt)
    # and linux-wait waits for the legs alone (Release.__init__). A rented backend (cpu-box, gpu-legs) rents inside
    # linux-builds, so there linux-builds still NEEDS cross-compile and nothing is rented before it passes. The table
    # below is that rented form; the workflow stays for manual use and for the Apple compile at integration.
    ("linux-builds", "core-linux", ["reuse-plan", "readiness"], None),
    ("macos-build", "macos", ["reuse-plan", "readiness"], "mac"),
    ("macos-smoke", "macos", ["macos-build"], "mac"),
    # THE APPLE ADAPTER GATE (2026-10-24, AGENTS.md "Framework adapters are the same API in another format"):
    # run_torch and the front-ends of the built macOS wheel, installed into a fresh venv, on MPS/Metal
    ("gate-apple", "macos", ["macos-smoke"], "mac"),
    # Andrew 2026-10-10: identity runs ONCE; a mismatch is a bug to fix, never a reason to rerun.
    # macos-self-test (the same `verify --tamper-test` macos-smoke runs on the same
    # wheel) and release-check (an Apple re-fit of the lanes the admitted table
    # already holds) are deleted: the table admit is the identity check.
    ("linux-wait", "core-linux", ["linux-builds", "cross-compile"], None),
    ("linux-assemble", "core-linux", ["linux-wait"], None),
    # linux-pack holds no "mac" token (2026-11-07): the token is exclusive, so it waited behind the whole
    # macOS pipeline (macos-build alone was 8582 s in 0.8.66 run e) although packing compiles nothing. It
    # takes one tools/mac_slot.py slot instead (step_linux_pack): the build holds 4 of the 5, the 5th packs.
    ("linux-pack", "core-linux", ["linux-assemble"], None),
    ("gpu-column-nvidia", "nvidia", ["linux-pack"], None),
    ("gpu-column-amd", "amd", ["linux-pack"], None),
    # linux-joint-diff is deleted (Andrew 2026-10-10: identity runs ONCE; a mismatch is a bug to fix, never a reason to rerun):
    # it re-diffed a second identity pass of the changed lanes against the Apple
    # re-fit; NVIDIA == AMD is decided once, by the admitted table.
    # THE CORE FIRST, THE LINUX `mojolearn` LAST (2026-10-20): each vendor
    # requires mojolearn-core at its version, and the file-free mojolearn
    # requires the core and both vendors, so each is resolvable only once
    # what it requires is on the index
    ("publish-core-linux", "core-linux", ["linux-pack"], "dispatch"),
    ("publish-nvidia", "nvidia", ["gpu-column-nvidia", "publish-core-linux"], "dispatch"),
    ("publish-amd", "amd", ["gpu-column-amd", "publish-core-linux"], "dispatch"),
    ("publish-meta-linux", "meta-linux", ["publish-core-linux", "publish-nvidia", "publish-amd"], "dispatch"),
    ("publish-macos", "macos", ["macos-smoke", "gate-apple"], "dispatch"),
    ("finish-line", "finish", ["freeze-commit"], None),
    ("record", "finish", ["finish-line"], None),
]
#: Steps that wait for others to SETTLE (done, failed or blocked), not succeed.
AFTER = {"finish-line": ["publish-core-linux", "publish-nvidia", "publish-amd",
                         "publish-meta-linux", "publish-macos"],
         # with --gpu-smoke the core publishes on a column receipt: wait for both columns to settle
         "publish-core-linux": ["gpu-column-nvidia", "gpu-column-amd"]}
#: A PIPELINE: named builds, named checks, one publish, and the platform it
#: ships (what published_platforms() says: `linux` is the core's).
PIPELINES = {
    "macos": dict(builds=["macos-build"], checks=["macos-smoke", "gate-apple"],
                  publish="publish-macos",
                  platform="macos"),
    "core-linux": dict(builds=["linux-builds", "linux-wait", "linux-assemble", "linux-pack"],
                       checks=["cross-compile"], publish="publish-core-linux", platform="linux"),
    "nvidia": dict(builds=[], checks=["gpu-column-nvidia"], publish="publish-nvidia", platform="nvidia"),
    "amd": dict(builds=[], checks=["gpu-column-amd"], publish="publish-amd", platform="amd"),
    "meta-linux": dict(builds=[], checks=[], publish="publish-meta-linux", platform="linux-meta"),
}
#: split package -> (PyPI project, wheel-name prefix); bindings/mojolearn/gpu_plugins.py.
#: "linux" is mojolearn-core, "linux-meta" the file-free Linux mojolearn.
SPLIT_PACKAGES = {"linux": (GPU_PACKAGES["CORE_DISTRIBUTION"], GPU_PACKAGES["CORE_WHEEL_NAME"]), **{
    row["profile"]: (row["distribution"], row["wheel_name"])
    for row in GPU_PACKAGES["distribution_rows"]()},
    "linux-meta": (GPU_PACKAGES["META_DISTRIBUTION"], GPU_PACKAGES["META_WHEEL_NAME"])}
#: the split packages that carry GPU sets (every one but the core and the meta wheel)
PLUGIN_PACKAGES = tuple(k for k in SPLIT_PACKAGES if k not in ("linux", "linux-meta"))
#: split packages earlier releases published that this one does not: read only from a previous
#: release's record (its PTX bytes, release_reuse), never packed or published (2026-11-05).
LEGACY_SPLIT_PACKAGES = ("nvidia-ptx",)
#: what `pip install <project>` must resolve on Linux: package -> the split packages it installs
LINUX_RESOLVES = {"linux": ("linux",),
                  "linux-meta": tuple(SPLIT_PACKAGES),
                  **{k: ("linux", k) for k in PLUGIN_PACKAGES
                     if GPU_PACKAGES["PAYLOADS"][k]["role"] == "vendor"}}
# Vendor wheels retain separate native execution columns for every hardware slot.
NATIVE_COLUMNS = {"nvidia": ("nvidia", "nvidia-hopper"), "amd": ("amd",)}
if set(NATIVE_COLUMNS) != {r["profile"] for r in GPU_PACKAGES["distribution_rows"]() if r["role"] == "vendor"}:
    raise RuntimeError("every released vendor requires hardware qualification columns")
STEP_TABLE.insert(STEP_TABLE.index(next(r for r in STEP_TABLE if r[0] == "gpu-column-amd")),
                  ("gpu-column-nvidia-hopper", "nvidia", ["linux-pack"], None))
# RELEASES RENT NOTHING (2026-10-08, Andrew: "let's deprecate the per-architecture
# rented smoke"). The Ada and AMD columns run on the nv and amd boxes we hold
# (--smoke-via lq); the Hopper column runs only on a held Hopper box
# (--hopper-box), so publish-nvidia no longer NEEDS it: it waits for it to
# settle (AFTER) and requires its PASS only when a Hopper box was held
# (Release.hopper_required). When the release includes a native Hopper set,
# its packaging notes record whether that target went unsmoked.
PIPELINES["nvidia"]["checks"].append("gpu-column-nvidia-hopper")
AFTER["publish-nvidia"] = ["gpu-column-nvidia-hopper"]
#: where --smoke-via lq runs each column: the lq box and the column's tag stem
#: the held lq box per GPU column; MOJOLEARN_RELEASE_NV_BOX / _AMD_BOX pick another held box of the same
#: hardware (e.g. nv2, the second L40S, when nv is released)
LQ_COLUMN_BOX = {"nvidia": os.environ.get("MOJOLEARN_RELEASE_NV_BOX", "nv"),
                 "amd": os.environ.get("MOJOLEARN_RELEASE_AMD_BOX", "amd")}
#: the sm_90a set's line when no Hopper box is held
HOPPER_NOT_RUN = "not run (no Hopper box held)"
PUBLISH_STEPS = tuple(pipeline["publish"] for pipeline in PIPELINES.values())
AFTER["finish-line"] = list(PUBLISH_STEPS)
# Owner clarification 2026-10-25: publication uses release-light-v1 against
# the exact installed candidate wheels on held boxes, with no performance race.
# The explicit performance-campaign-v1 profile retains historical campaigns;
# performance evidence remains required for claims and default promotions.
# Every publication still waits for both actual candidate gate verdicts.
GATE_VENDORS = {"nvidia": "publish-nvidia", "amd": "publish-amd"}
STEP_TABLE[STEP_TABLE.index(next(r for r in STEP_TABLE if r[0] == "finish-line")):0] = [
    ("gate-" + v, "finish", ["linux-pack"], None) for v in GATE_VENDORS]
# There is no candidate-version PyPI prerequisite: both gates install the
# local core/vendor files emitted by linux-pack, including NVIDIA's PTX wheel.
STEP_TABLE = [(name, pipeline, needs + (["gate-"+v for v in GATE_VENDORS] if name.startswith('publish-') else []), resource)
              for name, pipeline, needs, resource in STEP_TABLE]
AFTER["record"] = ["gate-" + v for v in GATE_VENDORS]
# THE GATE BOXES AS STEPS (lane release-no-hands, 2026-11-04; ORCHESTRATOR ONLY, MOJOLEARN_ORCHESTRATOR=1):
# gate-boxes brings up what the box steps need (the shared NVIDIA pod, tools/nvidia_central.sh up 1, and the
# DigitalOcean AMD droplet, tools/do_amd_steward.sh up), records both in the state, holds the pod busy and
# renews the droplet's lease while a box step is pending (Release.BoxKeeper); boxes-down pulls every box job's
# results home (tools/box_persist.py fetch --tag) and takes down what gate-boxes rented once every box step
# has settled. Never an Apple machine.
#: box step -> the vendor box it runs on
BOX_CONSUMERS = {"gate-" + v: v for v in GATE_VENDORS}
STEP_TABLE.insert(STEP_TABLE.index(next(r for r in STEP_TABLE if r[0] == "gate-nvidia")),
                  ("gate-boxes", "finish", ["linux-pack"], "boxes"))
STEP_TABLE = [(name, pipeline, needs + (["gate-boxes"] if name in BOX_CONSUMERS else []), resource)
              for name, pipeline, needs, resource in STEP_TABLE]
# THE PUBLISHED CHECK (Andrew, 2026-11-27): after publication ONE step, `published`, runs ONE CPU job on a free
# GitHub runner (.github/workflows/published-check.yml -> bindings/pypi/release_published_install.py check): every published
# candidate file downloaded from PyPI and its sha256 equal to the candidate's, `pip install mojolearn==<version>`,
# `import mojolearn`, `python -m mojolearn verify --quick`. It rents nothing and runs no GPU: the published bytes are
# hash-identical to the tested candidate, so a GPU rerun proves nothing new (AGENTS.md "No re-verification of green
# work"). Like finish-line it waits for every publish to SETTLE and checks what is published.
# REMOVED with it: the published-apple / published-nvidia / published-amd steps (a bytes check on the Mac with the
# gate's receipts by reference, admitted into the requirements ledger as published-<vendor> rows), the inert
# --published-smoke / --published-smoke-reason options and PUBLISHED_SMOKE_STEPS, and the GPU-box producer
# tools/ops/published_install.py + published_install_job.sh. Recoverable at eec67ac1204b.
STEP_TABLE.insert(STEP_TABLE.index(next(r for r in STEP_TABLE if r[0] == "record")),
                  ("boxes-down", "finish", [], "boxes"))
STEP_TABLE.insert(STEP_TABLE.index(next(r for r in STEP_TABLE if r[0] == "boxes-down")),
                  ("published", "finish", ["freeze-commit"], None))
AFTER["published"] = list(PUBLISH_STEPS)
AFTER["boxes-down"] = ["gate-boxes", *BOX_CONSUMERS]
AFTER["record"] = AFTER["record"] + ["published"]

# IDENTITY ONCE, ON THE FROZEN SOURCE (lane identity-once-on-frozen-source, Andrew 2026-11-05; the core verify's form,
# lane verify-in-core 2026-12-08). identity-at-freeze checks, right after freeze-commit and BEFORE anything is built
# or rented, that the frozen source's core verify table (core/verify_table.mojo, compiled into every library) is what
# its recorded references and conformance cases give (tools/ops/gen_verify_table.py --check): rehearsal and
# cross-compile (so, through reuse-plan and linux-wait, every build, box and publish) need it. Until d644b934fd it ran
# tools/identity_at_freeze.py over the old package's reference table.
STEP_TABLE.insert(STEP_TABLE.index(next(r for r in STEP_TABLE if r[0] == "freeze-commit")) + 1,
                  ("identity-at-freeze", "common", ["freeze-commit"], None))
STEP_TABLE = [(name, pipeline, [("identity-at-freeze" if n == "freeze-commit" else n) for n in needs]
               if name in ("rehearsal", "cross-compile") else needs, resource)
              for name, pipeline, needs, resource in STEP_TABLE]

# THE CORE VERIFY'S OWN STEPS (CoreVerifyColumns, 2026-12-08): identity-cpu, the CPU column on this machine from the
# frozen source's host library (it needs no wheel, so it runs right after identity-at-freeze, and gate-boxes needs it:
# nothing is rented before the CPU column passed), and identity-admit (every column admissible, each compared with the
# CPU column by the core). The ordering around them (identity-admit after every column, every publish after it) is
# added per run (Release.__init__).
STEP_TABLE.insert(STEP_TABLE.index(next(r for r in STEP_TABLE if r[0] == "finish-line")),
                  ("identity-cpu", "finish", ["identity-at-freeze"], None))
STEP_TABLE.insert(STEP_TABLE.index(next(r for r in STEP_TABLE if r[0] == "finish-line")),
                  ("identity-admit", "finish", ["linux-pack"], None))

#: NO IDENTITY LANE AFTER THE FIRST PUBLISH (Andrew 2026-11-05). The steps that run the core verify on a device
#: (CoreVerifyColumns, 2026-12-08): identity-cpu (the CPU column), gate-apple (the Apple column) and the NVIDIA/AMD
#: gates (their GPU columns on the held boxes, beside the gate job's device checks). macos-smoke and the gpu-column-*
#: steps ran the old package's wheel smokes until d644b934fd and run no lane now. Every publish waits for each of them
#: to settle (AFTER), and each refuses to launch once any platform of this release is published
#: (Release.refuse_device_lanes_after_publish); tools/test_identity_once.py holds both.
DEVICE_LANE_STEPS = ("identity-cpu", "gate-apple", "gate-nvidia", "gate-amd")
for _publish in PUBLISH_STEPS:
    AFTER[_publish] = list(dict.fromkeys(AFTER.get(_publish, []) + list(DEVICE_LANE_STEPS)))

# THE FULL NATIVE CHECKS WITH EVERY BUILD (Andrew, 2026-12-04; lane ci-native-checks; tools/release_native_checks.py).
# native-checks dispatches .github/workflows/native-checks.yml suite=checks (the CPU column) for the frozen commit
# right after freeze-commit, beside the Linux legs, and waits for it while they compile; every publish (and so the
# TestPyPI rehearsal, wire_rehearsal below) NEEDS it, so a release refuses to publish on any failing native check. A
# measurement build (tools/release.py candidate) runs the same step and reports without refusing. From 2026-11-26
# only host-parse ran in CI and 97 failing checks went unseen. native-checks-gpu submits the GPU column
# (tools/ops/native_checks_gpu_job.sh, NVIDIA only) to the pod gate-boxes holds, as owed evidence: it waits for
# nothing and gates nothing; boxes-down waits for it to settle (the pod also refuses to go down with a queued job).
NATIVE_CHECKS_STEP = "native-checks"
NATIVE_CHECKS_GPU_STEP = "native-checks-gpu"
STEP_TABLE.insert(STEP_TABLE.index(next(r for r in STEP_TABLE if r[0] == "readiness")),
                  (NATIVE_CHECKS_STEP, "common", ["freeze-commit"], None))
STEP_TABLE.insert(STEP_TABLE.index(next(r for r in STEP_TABLE if r[0] == "boxes-down")),
                  (NATIVE_CHECKS_GPU_STEP, "finish", ["gate-boxes"], None))
STEP_TABLE = [(name, pipeline, needs + ([NATIVE_CHECKS_STEP] if name in PUBLISH_STEPS else []), resource)
              for name, pipeline, needs, resource in STEP_TABLE]
AFTER["boxes-down"] = AFTER["boxes-down"] + [NATIVE_CHECKS_GPU_STEP]
AFTER["record"] = AFTER["record"] + [NATIVE_CHECKS_STEP, NATIVE_CHECKS_GPU_STEP]

# THE TESTPYPI REHEARSAL (lane release-testpypi-rehearsal, Andrew 2026-11-06: everything that can be checked
# before the real publish is checked before it). Inside --publish pypi, testpypi-rehearsal runs after every check
# a publish needs or waits for (the gates, the one verification round) and BEFORE the first publish step; every
# publish step needs it. It uploads the exact gated wheels to TestPyPI, resolves every package set there with our
# project names pinned to TestPyPI (bindings/pypi/release_testpypi_rehearsal.py), compares every file's sha256 with the
# gated wheel's and installs and imports the macOS wheel on this Mac. Any failure stops the release before the
# real PyPI sees anything. It needs what EVERY publish needs (both gates) and waits for the rest to settle, so a
# failed macOS pipeline still lets the Linux packages rehearse and publish (each publish then checks that the
# rehearsal covered its own bytes: Release.publish).
REHEARSAL_STEP = "testpypi-rehearsal"
STEP_TABLE.insert(STEP_TABLE.index(next(r for r in STEP_TABLE if r[0] == PUBLISH_STEPS[0])),
                  (REHEARSAL_STEP, "finish", [], "dispatch"))


def wire_rehearsal(needs, after):
    """(needs, after) with testpypi-rehearsal needing what every publish needs, waiting for everything else a
    publish needs or waits for, and every publish needing it. Idempotent: rerun after the per-run graph changes
    (--identity-on-wheels, a held Hopper box)."""
    publishes = [s for s in PUBLISH_STEPS if s in needs]
    def own(p):
        return [d for d in needs[p] if d not in PUBLISH_STEPS and d != REHEARSAL_STEP]
    common = [d for d in own(publishes[0]) if all(d in own(p) for p in publishes)]
    settle = list(dict.fromkeys(d for p in publishes for d in own(p) + list(after.get(p, ()))
                                if d not in PUBLISH_STEPS and d != REHEARSAL_STEP and d not in common))
    needs = dict(needs, **{REHEARSAL_STEP: common},
                 **{p: needs[p] + ([] if REHEARSAL_STEP in needs[p] else [REHEARSAL_STEP]) for p in publishes})
    return needs, dict(after, **{REHEARSAL_STEP: settle})


_needs, AFTER = wire_rehearsal({s: n for s, _, n, _ in STEP_TABLE}, AFTER)
STEP_TABLE = [(name, pipeline, _needs[name], resource) for name, pipeline, _, resource in STEP_TABLE]

PIPELINE_OF = {s: p for s, p, _, _ in STEP_TABLE}
NEEDS = {s: n for s, _, n, _ in STEP_TABLE}
RESOURCE = {s: r for s, _, _, r in STEP_TABLE}


def receipt_plugins(results):
    """{wheel file name: sha256} of the split plugins a smoke receipt installed."""
    d = read_json(results) or {}
    return {Path(p.get("wheel", "")).name: p.get("wheel_sha256") for p in d.get("plugins") or [] if isinstance(p, dict)}


def merge_split(wheels, out):
    """The combined wheel a published split set is a partition of, for the
    reuse assembly (release_reuse.assemble_linux reads one wheel): every
    payload member of every wheel, and the core's .dist-info with its
    LINUX_PAYLOAD.json's `split` role dropped. A plugin that was not
    published leaves its members out; assembly then refuses to take them."""
    # the core: mojolearn_core-* since 2026-10-20, mojolearn-* (with files) before
    core = next((w for w in wheels if Path(w).name.startswith(GPU_PACKAGES["CORE_WHEEL_NAME"] + "-")), None) \
        or next(w for w in wheels if Path(w).name.startswith("mojolearn-"))
    members = {}
    for w in wheels:
        with zipfile.ZipFile(w) as z:
            for n in z.namelist():
                top = n.split("/")[0]
                if n.endswith("/") or (top.endswith(".dist-info") and w != core):
                    continue
                data = z.read(n)
                if top.endswith(".dist-info") and n.endswith("/LINUX_PAYLOAD.json"):
                    doc = json.loads(data)
                    doc.pop("split", None)
                    for mapping in ("extensions", "binding_origin"):
                        if mapping in doc:
                            doc[mapping] = {release_reuse.legacy_archive_path(k): v
                                            for k, v in doc[mapping].items()}
                    data = (json.dumps(doc, sort_keys=True, indent=2) + "\n").encode()
                n = release_reuse.legacy_archive_path(n)
                if n in members and members[n] != data:
                    raise StepFailed(f"conflicting split-wheel member: {n}")
                members[n] = data
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w") as z:
        for n, data in members.items():
            z.writestr(n, data)
    return Path(out)


class StepFailed(Exception):
    pass


class StepHeld(StepFailed):
    """Stopped on purpose (publication without --publish), not broken."""


# THE MEASUREMENT SMOKE'S SUMMARY under a gate's out (tools/ops/release_gate_job.sh phase measuresmoke; the one gate job
# runs it last). <out>/measuresmoke-job/ held it before 2026-11-08 (a gate of an earlier freeze). These three helpers
# came from tools/release_identity_wheels.py with the rest of its mixin (removed 2026-12-08, see THE CORE VERIFY below).
MEASURE_JOB_DIR = "measuresmoke-job"


def measure_smoke_summary(output):
    """<gate out>/measuresmoke/measuresmoke.json (tools/release_measurement_smoke.py SUMMARY)."""
    import release_measurement_smoke as MS
    path = Path(output) / "measuresmoke" / MS.SUMMARY
    legacy = Path(output) / MEASURE_JOB_DIR / "measuresmoke" / MS.SUMMARY
    return legacy if not path.is_file() and legacy.is_file() else path


def measure_smoke_errors(output):
    """['measuresmoke: ...'] unless the measurement smoke's summary passes (tools/release_measurement_smoke.py)."""
    import release_measurement_smoke as MS
    return ["measuresmoke: " + e for e in MS.summary_errors(read_json(measure_smoke_summary(output)))]


def measure_smoke_note(output):
    """'<passed>/<plan> recipes' of a passing measurement smoke summary (for the PASS line)."""
    import release_measurement_smoke as MS
    doc = read_json(measure_smoke_summary(output)) or {}
    c = doc.get("counts") or {}
    return "%s/%s recipes (%s unsupported)" % (c.get(MS.PASS), doc.get("plan_count"), c.get(MS.UNSUPPORTED, 0))


# THE CORE VERIFY IS THE RELEASE'S ONE VERIFICATION (lane verify-in-core, 2026-12-08; Andrew: "MOVE EVERYTHING TO CORE
# AND RUN INSIDE CORE ... DO NOT USE OLD PYTHON ONLY CODE"; AGENTS.md "The old Python-only code is not used", "Verify
# once, before the release", "The CPU column is required"). Every column is the core verify (core/core_verify.mojo)
# of the C library built from the frozen source for that column (tools/ops/capi_build.sh), run by
# tools/record_identity_column.sh <label> <out> (tools/ops/core_verify_column.sh: the evidence document
# core-verify.json with every lane's digest and ns, the tamper test, the per-lane time budget). The CPU column first;
# every GPU column is checked by the core against the references the frozen source carries (core/verify_references.json,
# compiled into every library as core/verify_table.mojo); identity-admit has the core compare every column with the
# CPU column cell by cell (`python -m mojolearn_capi verify --compare A B`). The verdict: every column admissible=yes
# and every compare equal.
#
# REMOVED (recoverable at d644b934fd, the last commit that had them): the mixin tools/release_identity_wheels.py
# (IdentityOnWheels: the old package's wheel harness tools/identity_wheel_record.py on every device, the GitHub CPU
# workflow cpu-identity-gate.yml, tools/admit_identity_columns.sh on ref/<commit12>, the admitted table's data-only
# repack into the core and macOS wheels, the advance store of wheel records by content key, the family stages of the
# records, the device-check unit plan), tools/identity_at_freeze.py at the freeze, the macOS wheel self-test
# (`verify --tamper-test` of the old package) and the --gpu-smoke wheel columns against the admitted table.
#
#: column -> the C library target of its core verify (tools/ops/capi_build.sh --target; record_identity_column.sh's
#: label rule maps the label back to the same target)
CORE_COLUMN_TARGET = {"cpu": "host", "apple": "metal", "nvidia": "sm_89", "ptx": "sm_80", "amd": "gfx942"}
#: column -> the release step that runs it (identity-admit waits for every one)
CORE_COLUMN_STEP = {"cpu": "identity-cpu", "apple": "gate-apple", "nvidia": "gate-nvidia", "ptx": "gate-nvidia",
                    "amd": "gate-amd"}
CORE_RECEIPT_SCHEMA = "mojolearn.release-core-column.v1"
#: the reference files the CPU column's record writes (tools/ops/gen_verify_table.py --record): the frozen source
#: must already carry the CPU column's digests, because every library compiles them in
CORE_REFERENCE_FILES = ("core/verify_references.json", "core/verify_table.mojo")
#: record_identity_column.sh's last line
CORE_RECORDED_RE = re.compile(r"^\s*RECORDED (\S+) rc=(-?\d+) admissible=(yes|NO)\s*$", re.M)
#: the device slug of each vendor's column labels (MOJOLEARN_IDENTITY_LABEL_<VENDOR> overrides)
DEFAULT_LABEL_DEVICE = {"nvidia": "l40s", "amd": "mi300x"}


class CoreVerifyColumns:
    """The release's one verification, the core verify on every device (a mixin of Release).

      identity-at-freeze  the frozen source's verify table is what its references give (gen_verify_table.py --check)
      identity-cpu        THE CPU COLUMN, on this machine, from the host library of the frozen source; the record must
                          leave every reference as the frozen source has it (else HELD: commit the recorded files,
                          --refreeze), so every GPU library, built from the same source, carries the CPU digests
      gate-apple          the Apple column (metal), on this Mac under the Metal lock
      gate-nvidia         the NVIDIA columns (sm_89, and the PTX column sm_80) on the held pod, after the gate job
      gate-amd            the AMD column (gfx942) on the held AMD box, after the gate job (both vendors at once)
      identity-admit      every column admissible=yes, then the core's compare of each column with the CPU column
    """

    # ------------------------------------------------------------------ the one run is the only run
    def single(self):
        """THE ONE RUN IS THE ONLY RUN (2026-12-08): the core verify on every device, admitted once, is the release's
        one verification; the requirements ledger's identity rows and the old route behind them are gone, so this is
        always on (--identity-on-wheels is inert). Kept as a method: the Python adapter's publish steps ask it."""
        return True

    def strict(self):
        """--strict: every SOFT check is HARD (the behavior before 2026-11-08). Read defensively (partial Releases)."""
        return bool(getattr(getattr(self, "args", None), "strict", False))

    def soft_fail(self, vendor, name, reason, log=None):
        """Record one SOFT failure (soft-failures.json, the SOFT FAIL line, the notice); nothing in a dry run, a
        --status read or a partial Release without a release dir."""
        if getattr(self, "dry", False) or getattr(self, "readonly", False):
            return False
        try:
            rel = self.rel
        except (AttributeError, KeyError, TypeError):
            return False
        # the notice goes to <evidence root>/rel<ver>/ when the state is in its default place
        # (<evidence root>/release/<version>); any other state dir (--state-dir, the tests' fakes) keeps it there
        base = getattr(self, "base", None)
        root = None if base is None else (Path(base).parent.parent
                                          if Path(base).name == self.version and Path(base).parent.name == "release"
                                          else Path(base))
        return release_verdicts.record(rel, self.version, vendor, name, reason, log=log, say=self.say,
                                       evidence_root=root or Path(rel))

    def soft_judge(self, vendor, hard, soft):
        """(errors, soft_names): HARD errors stop the gate; each SOFT (name, reason, log) is recorded and lets it
        pass, unless --strict, which makes it an error again."""
        errors = list(hard)
        names = []
        for name, reason, log in soft:
            if release_verdicts.is_soft(name, self.strict()):
                self.soft_fail(vendor, name, reason, log)
                names.append(name)
            else:
                errors.append(reason)
        return errors, names

    def soft_failures(self):
        """Every SOFT failure recorded for this freeze (soft-failures.json), [] when none."""
        try:
            return release_verdicts.load(self.rel)
        except (AttributeError, KeyError, TypeError):
            return []

    def rebuild_all(self):
        """--rebuild-all: every family builds (the reuse plan); the core verify always runs every lane."""
        return bool(getattr(getattr(self, "args", None), "rebuild_all", False))

    def reuse(self):
        """Build reuse by family is the default (AGENTS.md part 4); --rebuild-all turns it off. The core verify of a
        column is never partial: it runs every lane, once per frozen source (its receipt, core_column_ok)."""
        return not self.rebuild_all()

    # ------------------------------------------------------------------ the columns
    def nvidia_columns(self):
        text = getattr(getattr(self, "args", None), "nvidia_columns", "") or "nvidia,ptx"
        cols = [c for c in text.split(",") if c]
        if not cols or any(c not in ("nvidia", "ptx") for c in cols) or len(set(cols)) != len(cols):
            raise SystemExit("release: --nvidia-columns is a comma list of nvidia, ptx (got %r)" % text)
        return cols

    def vendor_columns(self, vendor):
        return {"nvidia": self.nvidia_columns(), "amd": ["amd"], "apple": ["apple"], "cpu": ["cpu"]}[vendor]

    def core_columns(self):
        """Every column of this release's one verification, the CPU column first."""
        return ["cpu", "apple", *self.nvidia_columns(), "amd"]

    def label_device(self, vendor):
        env = os.environ.get("MOJOLEARN_IDENTITY_LABEL_" + vendor.upper(), "")
        if env:
            return env
        if vendor == "apple":
            try:
                brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                       text=True, timeout=10).stdout
            except (OSError, subprocess.SubprocessError):
                brand = ""
            return re.sub(r"[^a-z0-9]", "", brand.lower().replace("apple", "")) or "apple"
        return DEFAULT_LABEL_DEVICE[vendor]

    def core_label(self, column):
        """The column's label for tools/record_identity_column.sh (its prefix picks the target there too)."""
        if column == "cpu":
            return "cpu"
        return "%s-%s" % (column, self.label_device("nvidia" if column == "ptx" else column))

    def release_root(self):
        """<evidence>/release, where every release and measurement build keeps what is shared across freezes; a
        --state-dir elsewhere (the tests) keeps its own."""
        base = Path(self.base).parent
        ev = Path(getattr(self, "evidence", "") or base)
        return ev / "release" if base in (ev / "release", ev / "release-candidates") else base

    def advance_store(self):
        """Where measurement builds kept records made in advance (tools/release.py candidate --record prints it)."""
        return self.release_root() / "advance-records"

    def state_roots(self):
        """Every directory of release and measurement-build states whose retained receipts a reuse may read."""
        roots = [Path(self.base).parent, self.release_root(), self.release_root().parent / "release-candidates"]
        return [r for i, r in enumerate(roots) if r not in roots[:i]]

    def core_dir(self):
        return self.rel / "core-verify"

    def core_receipt_path(self, column):
        return self.core_dir() / ("%s.json" % column)

    def core_lib_dir(self):
        """Where this machine's core libraries are (--core-lib-dir, else <source checkout>/build/capi)."""
        given = getattr(getattr(self, "args", None), "core_lib_dir", "") or ""
        return Path(given) if given else Path(self.src) / "build" / "capi"

    @staticmethod
    def core_lib_name(target):
        """tools/ops/core_verify_column.sh's rule: mojolearn_core on the host, mojolearn_core_<target>_identical."""
        return "mojolearn_core" if target == "host" else "mojolearn_core_%s_identical" % target

    def core_column_ok(self, column):
        """(ok, why): this frozen source's receipt of COLUMN says rc 0 and admissible=yes, and its evidence is here.
        A column runs once per frozen source: every library of it is built from that source."""
        try:
            doc = read_json(self.core_receipt_path(column)) or {}
        except (AttributeError, KeyError, TypeError):
            return False, "no release dir"
        if doc.get("schema") != CORE_RECEIPT_SCHEMA or doc.get("source_commit") != self.commit:
            return False, "no core verify of column %s for %s" % (column, self.commit[:12])
        if doc.get("rc") != 0 or doc.get("admissible") != "yes":
            return False, "the %s column (%s) of the core verify: rc %s, admissible %s%s (%s)" % (
                column, doc.get("label"), doc.get("rc"), doc.get("admissible"),
                "; " + doc["reason"] if doc.get("reason") else "", doc.get("log"))
        if not Path(doc.get("evidence") or "/nonexistent").is_file():
            return False, "the %s column's evidence %s is gone" % (column, doc.get("evidence"))
        return True, "%s column admissible (core verify, %s)" % (column, doc.get("evidence"))

    def core_receipt(self, column, label, rc, admissible, evidence, where, log, reason=""):
        doc = dict(schema=CORE_RECEIPT_SCHEMA, column=column, label=label, target=CORE_COLUMN_TARGET[column],
                   source_commit=self.commit, rc=rc, admissible=admissible, evidence=str(evidence), where=where,
                   log=str(log), reason=reason, at=now())
        write_json(self.core_receipt_path(column), doc)
        return doc

    @staticmethod
    def core_recorded(text, label):
        """(rc, admissible) of LABEL's RECORDED line in TEXT (the last one naming <label>/core-verify.json), or None."""
        found = None
        for path, rc, admissible in CORE_RECORDED_RE.findall(text or ""):
            if path.endswith("/%s/core-verify.json" % label):
                found = (int(rc), admissible)
        return found

    # ------------------------------------------------------------------ the references the frozen source carries
    def core_reference_snapshot(self):
        src = Path(self.src)
        return {rel: ((src / rel).read_bytes() if (src / rel).is_file() else None) for rel in CORE_REFERENCE_FILES}

    def core_reference_restore(self, before):
        """[lanes whose recorded reference the CPU column's record moved]. The frozen checkout is put back as it was
        either way (the record's own stamp, its date and commit, is no change); the moved files are kept under
        <core-verify>/proposed/ for the operator to commit."""
        src = Path(self.src)

        def lanes(data):
            try:
                return (json.loads(data) or {}).get("lanes") or {}
            except (TypeError, ValueError):
                return {}
        after = {rel: ((src / rel).read_bytes() if (src / rel).is_file() else None) for rel in before}
        old, new = lanes(before[CORE_REFERENCE_FILES[0]]), lanes(after[CORE_REFERENCE_FILES[0]])
        moved = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        if moved:
            for rel, data in after.items():
                if data is not None:
                    dest = self.core_dir() / "proposed" / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)
        for rel, data in before.items():
            if after[rel] != data:
                if data is None:
                    (src / rel).unlink(missing_ok=True)
                else:
                    (src / rel).write_bytes(data)
        return moved

    # ------------------------------------------------------------------ a column on this machine (cpu, apple)
    def core_local_column(self, column, step):
        """COLUMN's core verify on this machine from its library in core_lib_dir (built from the frozen source:
        tools/ops/capi_build.sh --target <target> --mode identical in the source checkout, where that build fits, or
        --core-lib-dir). The Apple column holds the Metal lock. The CPU column's record must leave every reference
        as the frozen source has it: a lane recorded anew (OWED before) or moved HOLDS the release (the recorded
        files under <core-verify>/proposed/: commit them, --refreeze), because the references are compiled into
        every library of the release. Serial by nature: one process of the core verify, which spreads its lanes over
        the machine's cores itself (core/core_verify.mojo PARALLEL PLAN)."""
        ok, why = self.core_column_ok(column)
        if ok:
            return why + " (receipt exists)"
        self.refuse_device_lanes_after_publish(step)
        target = CORE_COLUMN_TARGET[column]
        lib_dir = self.core_lib_dir()
        lib = lib_dir / ("lib%s.%s" % (self.core_lib_name(target), "dylib" if sys.platform == "darwin" else "so"))
        if not self.dry and not lib.is_file():
            raise StepFailed("the %s column's core library %s is missing: build it from the frozen source %s "
                             "(bash tools/ops/capi_build.sh --target %s --mode identical, in %s or a checkout of the "
                             "same commit where the build fits) and pass --core-lib-dir" % (
                                 column, lib, self.commit[:12], target, self.src))
        label = self.core_label(column)
        out = self.core_dir()
        log = self.rel / ("core-verify-%s.log" % column)
        cmd = ["bash", str(Path(self.src) / "tools" / "record_identity_column.sh"), label, str(out)]
        if column == "apple":
            cmd = [PY, str(ROOT / "tools" / "mac_slot.py"), "--wait-timeout", "3600", "metal", "--", *cmd]
        before = self.core_reference_snapshot() if column == "cpu" and not self.dry else None
        rc = self.run(cmd, env=dict(LIB_DIR=str(lib_dir), COMMIT=self.commit, PYTHON=PY), log=log, cwd=self.src)
        if self.dry:
            return None
        moved = self.core_reference_restore(before) if before is not None else []
        got = self.core_recorded(log.read_text(errors="replace") if log.is_file() else "", label)
        rc_col, admissible = got if got else (rc if rc else 2, "NO")
        reason = ""
        if moved:
            admissible = "NO"
            reason = ("%d reference(s) recorded anew or moved (e.g. %s): the frozen source does not carry this "
                      "column's digests" % (len(moved), ", ".join(moved[:5])))
        self.core_receipt(column, label, rc_col, admissible, out / label / "core-verify.json", "this machine", log,
                          reason)
        if moved:
            raise StepHeld("the CPU column of %s recorded %s: commit %s from %s to the source, then --refreeze (every "
                           "library is built from the references it carries; bits change between versions, every "
                           "column together)" % (self.commit[:12], reason, ", ".join(CORE_REFERENCE_FILES),
                                                 self.core_dir() / "proposed"))
        ok, why = self.core_column_ok(column)
        if not ok:
            raise StepFailed(why + "; per step: %s" % (out / label / "SUMMARY.txt"))
        return why

    # ------------------------------------------------------------------ the GPU columns on the held boxes
    def core_box_script(self, vendor, columns, remote):
        """The one box command of VENDOR's owed COLUMNS, run in the box tree that gate-boxes synced to the frozen
        source (tools/ops/tree_commit.sh says which commit it holds; another one refuses). The libraries are built
        one after the other in that tree (tools/ops/capi_build.sh writes the generated sources it stages into the
        tree, so two builds in one tree would race on them), and each column's core verify starts as soon as its
        library is built, beside the next build; the core verify spreads its lanes over the box's cores itself. The
        vendors' columns run at once, each vendor on its own box (gate-nvidia and gate-amd run in parallel)."""
        q = shlex.quote
        lines = ["set -u", ". tools/ops/tree_commit.sh",
                 'have=$(tree_commit .)',
                 '[ "$have" = %s ] || { echo "core-verify: this tree holds ${have:-no commit}, not the frozen %s"; '
                 'exit 3; }' % (q(self.commit), self.commit[:12]),
                 "mkdir -p %s" % q(remote + "/out"), "pids="]
        for column in columns:
            target, label = CORE_COLUMN_TARGET[column], self.core_label(column)
            build = "%s/out/build-%s.log" % (remote, target)
            record = "%s/out/record-%s.log" % (remote, label)
            lines.append(
                "if bash tools/ops/capi_build.sh --target %s --mode identical > %s 2>&1; then "
                "( LIB_DIR=\"$PWD/build/capi\" COMMIT=%s bash tools/record_identity_column.sh %s %s > %s 2>&1; "
                "tail -n 3 %s ) & pids=\"$pids $!\"; "
                "else tail -n 5 %s; echo \"RECORDED %s/out/%s/core-verify.json rc=2 admissible=NO\"; fi"
                % (target, q(build), q(self.commit), q(label), q(remote + "/out"), q(record), q(record), q(build),
                   remote, label))
        lines.append("for p in $pids; do wait $p; done")
        return "bash -c " + q("\n".join(lines))

    def core_box_columns(self, vendor):
        """VENDOR's GPU columns of the core verify on the box this release holds (after the vendor's gate job, in the
        same step), the results brought home under <core-verify>/box-<vendor>/ and judged column by column."""
        columns = self.vendor_columns(vendor)
        owed = [c for c in columns if not self.core_column_ok(c)[0]]
        if not owed:
            return "; ".join(self.core_column_ok(c)[1] for c in columns) + " (receipts exist)"
        self.refuse_device_lanes_after_publish("gate-" + vendor)
        held = self.held_boxes().get(vendor)
        if not held and not self.dry:
            raise StepFailed("no %s box held for the core verify of %s: gate-boxes brings it up" % (
                vendor, ", ".join(owed)))
        c12 = self.commit[:12]
        remote = "/root/core-verify-%s" % c12
        script = self.core_box_script(vendor, owed, remote)
        log = self.rel / "gates" / ("core-verify-%s.log" % vendor)
        home = self.core_dir() / ("box-%s" % vendor)
        if home.exists() and not self.dry:
            # an earlier attempt's results are set aside, never read as this run's
            home.rename(home.with_name(home.name + ".replaced-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")))
        with self.box_job(vendor):
            if vendor == "nvidia":
                # synchronous on the pod, in the gate lane's tree; the results directory fetched home after
                rc = self.run(["bash", self.nvc(), "run", self.BOX_LANE, "--wait", "120", script], log=log)
                fetched = self.run(["bash", self.nvc(), "fetch", self.BOX_LANE, remote + "/out", str(home)],
                                   log=self.rel / "gates" / "core-verify-nvidia-fetch.log")
            else:
                # persisted from the box (tools/box_persist_run.sh through the provider's `run`), read back by its tag
                provider = (held or {}).get("provider") or "do"
                tag = "core-verify-amd-%s-%s" % (c12, dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
                rc = self.run(["bash", self.amd_script(provider), "run", tag, remote + "/out", script], log=log)
                text = log.read_text(errors="replace") if log.is_file() and not self.dry else ""
                m = self.BOX_TAG_RE.search(text)
                tag = next((g for g in m.groups() if g), tag).rstrip(".,;)") if m else tag
                fetched = self.run([PY, self.box_persist(), "fetch", "--tag", tag, "--dest", str(home), "--extract"],
                                   log=self.rel / "gates" / "core-verify-amd-fetch.log")
        if self.dry:
            return None
        text = log.read_text(errors="replace") if log.is_file() else ""
        lines, bad = [], []
        for column in owed:
            label = self.core_label(column)
            evidence = next(iter(sorted(home.rglob("%s/core-verify.json" % label))), None) if home.is_dir() else None
            got = self.core_recorded(text, label)
            rc_col, admissible = got if got else (rc if rc else 2, "NO")
            reason = "" if evidence else "its evidence did not come home (fetch rc %s)" % fetched
            self.core_receipt(column, label, rc_col, admissible if evidence else "NO",
                              evidence or home / label / "core-verify.json", "%s box %s" % (
                                  vendor, (held or {}).get("pod") or (held or {}).get("droplet")), log, reason)
            ok, why = self.core_column_ok(column)
            (lines if ok else bad).append(why)
        if bad:
            raise StepFailed("the core verify on the %s box: %s (box exit %s)" % (vendor, "; ".join(bad), rc))
        return "; ".join(lines)

    # ------------------------------------------------------------------ the Python adapter's questions
    def apple_identity_ok(self):
        return self.core_column_ok("apple")

    def lanes_owed(self, column):
        """[] when COLUMN's core verify is admissible for this freeze, else None (the core verify runs every lane)."""
        return [] if self.core_column_ok(column)[0] else None

    def apple_adapter_unit_ok(self):
        """The Apple adapter smoke is judged by its receipt for this wheel (apple_adapters_ok) alone."""
        return False

    # ------------------------------------------------------------------ the admission
    def admitted(self):
        return self.state.get("identity_admitted") if (self.state.get("identity_admitted") or {}).get(
            "source_commit") == self.commit else None

    def core_compare(self, columns):
        """{column: (rc, log)}: the core's own cell-by-cell compare of each column's evidence with the CPU column's
        (`python -m mojolearn_capi verify --compare CPU COLUMN`, through the host library on this machine), the
        columns at once (independent units, one process each)."""
        import concurrent.futures
        lib_dir = self.core_lib_dir()
        cpu = (read_json(self.core_receipt_path("cpu")) or {}).get("evidence", "<cpu core-verify.json>")
        env = dict(PYTHONPATH=str(Path(self.src) / "python_capi"), MOJOLEARN_LIB_DIR=str(lib_dir),
                   MOJOLEARN_LIB_NAME=self.core_lib_name("host"))

        def one(column):
            other = (read_json(self.core_receipt_path(column)) or {}).get("evidence", "<%s core-verify.json>" % column)
            log = self.core_dir() / "compare" / ("cpu-vs-%s.log" % column)
            return column, (self.run([PY, "-m", "mojolearn_capi", "verify", "--compare", str(cpu), str(other)],
                                     env=env, log=log, cwd=self.src), log)
        others = [c for c in columns if c != "cpu"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(others), os.cpu_count() or 1))) as pool:
            return dict(pool.map(one, others))

    def step_identity_admit(self):
        """IDENTITY-ADMIT: every column of the core verify (CPU, Apple, NVIDIA, PTX, AMD) admissible=yes for this
        frozen source, then the core compares each with the CPU column cell by cell. The references are the frozen
        source's own (identity-cpu held the release otherwise), so nothing is committed or repacked here: the wheels
        ship as built and gated."""
        done = self.admitted()
        if done:
            return "admitted %d core verify column(s) at %s (exists)" % (len(done.get("columns") or {}),
                                                                         self.commit[:12])
        owed = [step for step in ("identity-cpu", "gate-apple", "gate-nvidia", "gate-amd") if not self.recorded(step)]
        if owed:
            names = {"gate-nvidia": "nvidia", "gate-amd": "amd", "gate-apple": "apple", "identity-cpu": "cpu"}
            raise StepFailed("owed: %s (%s not passed): nothing is admitted; every admissible column is kept for this "
                             "frozen source, so a rerun runs only what is owed" % (
                                 ", ".join(names[s] for s in owed), ", ".join(owed)))
        columns = self.core_columns()
        if self.dry:
            self.say("  would compare %s with the cpu column (python -m mojolearn_capi verify --compare)"
                     % ", ".join(c for c in columns if c != "cpu"))
            return None
        bad = [why for c in columns for ok, why in [self.core_column_ok(c)] if not ok]
        if bad:
            raise StepFailed("not admitted: " + "; ".join(bad))
        compares = self.core_compare(columns)
        differ = ["%s (rc %s, %s)" % (c, rc, log) for c, (rc, log) in sorted(compares.items()) if rc != 0]
        if differ:
            raise StepFailed("the core's compare with the cpu column: %s differ; a cross-vendor difference is a bug to "
                             "fix in code, never a reference to regenerate" % ", ".join(differ))
        refs = Path(self.src) / CORE_REFERENCE_FILES[0]
        doc = dict(source_commit=self.commit, commit=self.commit, recorded=len(columns),
                   columns={c: read_json(self.core_receipt_path(c)) for c in columns},
                   compares={c: dict(rc=rc, log=str(log)) for c, (rc, log) in compares.items()},
                   table_sha256=sha256(refs) if refs.is_file() else None,
                   at=dt.datetime.now(dt.timezone.utc).isoformat(), soft_failures=self.soft_failures())
        # the wheels as gated: what the steps after this one ship and compare to (Release.publication_gate)
        doc["wheels"] = self.admitted_wheels()
        with self._lock:
            self.state["identity_admitted"] = doc
            self.save()
        write_json(self.core_dir() / "admitted.json", doc)
        return "admitted %d core verify columns of %s, each equal to the cpu column" % (len(columns), self.commit[:12])

    def shipped_wheel(self, platform, wheel):
        """The bytes a publish ships: the wheel as built and gated (no repack since 2026-12-08), only once
        identity-admit admitted this frozen source."""
        if wheel is None or platform not in ("linux", "macos"):
            return wheel
        if not self.admitted():
            raise StepFailed("identity-admit has not admitted %s: nothing is published before the core verify of "
                             "every column is admitted" % self.commit[:12])
        return wheel

# THE ADAPTERS' PUBLICATION STEPS (lane RELSPLIT, 2026-12-05: PyPI is a property of the Python adapter, not of the
# core). This driver registers every step in the one graph above; the steps that put an adapter's packages on its
# index are implemented in the adapter's own tree as a mixin of Release, listed here. The Python adapter's:
# bindings/pypi/release_pypi.py (testpypi-rehearsal, publish-*, finish-line, published), which reads this module's
# globals through `R` at call time. Another adapter appends its own mixin; none of them touches another.
sys.path.insert(0, str(ROOT / "bindings" / "pypi"))
import release_pypi  # noqa: E402
release_pypi.R = sys.modules[__name__]
ADAPTER_RELEASE_STEPS = (release_pypi.PyPIRelease,)


# ---------------------------------------------------------------- the run

def wheel_marker(wheel):
    """The parsed gpu_plugin.json of a vendor plugin wheel."""
    with zipfile.ZipFile(wheel) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".dist-info/gpu_plugin.json"))
        return json.loads(archive.read(name))

class BoxKeeper:
    """KEEPS THE RELEASE'S BOXES while a box step is pending (lane release-no-hands, 2026-11-04): a thread of
    the release process (an active controller, never a background service; it ends with the run).

    NVIDIA: the shared pod deletes itself 60 idle minutes after it was last busy, and a pod is busy while an
    `nvidia_central.sh sh` command runs, so one hold runs there (`sh <lane> <wait for the release file>`, at
    most Release.HOLD_MAX_S, started again while still needed), never a hand `sleep` on the Mac. It ends when
    nothing is pending: the release file is touched through the same wrapper and the hold exits.
    AMD: the droplet's lease is renewed (`do_amd_steward.sh extend AMD_RENEW_MIN`) every AMD_RENEW_EVERY_S.
    A held box whose state is gone (Release.box_alive false: the pod's watcher retired it, the droplet's state
    was removed) is logged at once as "BOX LOST <vendor> <box> at <time>" and dropped from the held boxes, so
    the next box step's gate-boxes rents (or adopts) a live one instead of copying to a dead box. A tick that
    raises is logged and retried: the keeper never dies quietly while the release waits (the AMD lease would
    then run out under a long Mac-side stretch)."""

    def __init__(self, release):
        self.r = release
        self.hold = None
        self._stop = threading.Event()
        self.thread = None
        self.release_file = f"/root/release-hold/{release.version}-{release.commit[:12]}.release"

    def hold_command(self):
        f = self.release_file
        return (f"mkdir -p {shlex.quote(str(Path(f).parent))}; rm -f {shlex.quote(f)}; "
                f"end=$(( $(date +%s) + {self.r.HOLD_MAX_S} )); "
                f"while [ ! -e {shlex.quote(f)} ] && [ $(date +%s) -lt $end ]; do sleep 30; done; echo RELEASE-HOLD-END")

    def start_hold(self):
        log = self.r.rel / "boxes" / "nvidia-hold.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["bash", self.r.nvc(), "sh", self.r.BOX_LANE, self.hold_command()]
        self.r.say(f"  box keeper: holding the NVIDIA pod busy: {' '.join(shlex.quote(c) for c in cmd[:4])} <hold>")
        with open(log, "a") as fh:
            self.hold = self.r.box_popen(cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=fh,
                                         stderr=subprocess.STDOUT)

    def end_hold(self):
        if self.hold is None:
            return
        if self.hold.poll() is None:
            self.r.run(["bash", self.r.nvc(), "sh", self.r.BOX_LANE, f"mkdir -p /root/release-hold && touch "
                        f"{shlex.quote(self.release_file)}"], log=self.r.rel / "boxes" / "nvidia-hold-release.log")
            try:
                self.hold.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self.hold.terminate()
        self.hold = None

    def renew_amd(self, rec):
        if self.r.clock() - float(rec.get("lease_extended_at") or 0) < self.r.AMD_RENEW_EVERY_S:
            return
        provider = rec.get("provider") or "do"
        rc = self.r.run(["bash", self.r.amd_script(provider), "extend", str(self.r.AMD_RENEW_MIN)],
                        env=self.r.amd_env(provider), log=self.r.rel / "boxes" / "amd-extend.log")
        with self.r._lock:
            # a failed renewal is retried five minutes later, before the lease can run out
            rec["lease_extended_at"] = self.r.clock() - (0 if rc == 0 else self.r.AMD_RENEW_EVERY_S - 300)
            self.r.save()

    def box_lost(self, vendor, rec):
        box = rec.get("pod") or rec.get("droplet") or "?"
        at = now()
        self.r.say(f"  BOX LOST {vendor} {box} at {at}: its state is gone while this release holds it; "
                   f"the next box step's gate-boxes brings up a live one")
        with self.r._lock:
            rec["lost"] = at
            self.r.save()
        if vendor == "nvidia":
            self.hold = None   # its ssh ends with the pod

    def tick(self):
        """One pass; the vendors still needed."""
        need = self.r.boxes_pending()
        held = self.r.held_boxes()
        for vendor in sorted(need & set(held)):
            if not self.r.box_alive(vendor, held[vendor]):
                self.box_lost(vendor, held.pop(vendor))
        if "nvidia" in need and "nvidia" in held:
            rc = None if self.hold is None else self.hold.poll()
            if rc not in (None, 0):
                self.r.say(f"  box keeper: the NVIDIA hold on {held['nvidia'].get('pod')} ended rc {rc} at {now()}; "
                           f"started again (a lost pod is reported BOX LOST once its state is retired)")
            if self.hold is None or rc is not None:
                self.start_hold()
        else:
            self.end_hold()
        if "amd" in need and "amd" in held:
            self.renew_amd(held["amd"])
        try:
            self.r.watch_idle_boxes()
        except Exception as exc:  # noqa: BLE001 - the watchdog reports; it never stops the keeper
            self.r.say(f"  idle-box watchdog: {type(exc).__name__}: {exc}")
        return need & set(held)

    def loop(self):
        try:
            while not self._stop.is_set():
                try:
                    left = self.tick()
                except Exception as exc:   # noqa: BLE001 -- the keeper outlives one bad pass
                    self.r.say(f"  box keeper: a pass failed ({exc!r}); retried in {self.r.KEEPER_TICK_S} s")
                    left = True
                if not left:
                    break
                self._stop.wait(self.r.KEEPER_TICK_S)
        finally:
            self.end_hold()

    def start(self):
        self.thread = threading.Thread(target=self.loop, name="release-box-keeper", daemon=True)
        self.thread.start()

    def alive(self):
        return self.thread is not None and self.thread.is_alive()

    def stop(self):
        self._stop.set()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=300)
        self.end_hold()


def ledger_on(release):
    """Release.ledger_on for any release-like object (the tests' partial contexts keep the ledger)."""
    single = getattr(release, "single", None)
    if not callable(single):
        return True
    return not single()


class Release(*ADAPTER_RELEASE_STEPS, CoreVerifyColumns):
    STEPS = [s for s, _, _, _ in STEP_TABLE]
    #: Every other step checks its own OUTPUT each time and returns at once when
    #: it is already there (a wheel of this commit, a PASSED receipt for that
    #: wheel); these are skipped on their record
    #: (finish-line and record: when the platforms they covered are still the
    #: published ones).
    SKIP_IF_RECORDED = {"identity-at-freeze", "rehearsal", "cross-compile", "finish-line", "published", "record",
                        "identity-cpu", "identity-admit", *PUBLISH_STEPS,
                        # recorded done only at this commit: a release's when every check passed (it refuses
                        # otherwise), a measurement build's with its verdict; the GPU column's job was submitted
                        NATIVE_CHECKS_STEP, NATIVE_CHECKS_GPU_STEP}

    def __init__(self, args, runner=None):
        self.args = args
        self.version = args.version
        if release_reuse.LINUX_SETS != release_reuse.ALL_LINUX_SETS and not getattr(args, "candidate_version", ""):
            # --targets (release_reuse.scope_linux_sets) is a measurement build's; a release builds every set
            raise SystemExit("release: the Linux sets are scoped to "
                             + ",".join(a for _, a in release_reuse.LINUX_SETS) + "; a release builds every set")
        self.release_modes = release_reuse.parse_modes(getattr(args, "release_modes", None)
                                                       or release_reuse.release_modes())
        ev = Path(os.environ.get("MOJOLEARN_EVIDENCE_ROOT", os.path.expanduser("~/mojolearn-evidence")))
        self.base = Path(args.state_dir) if args.state_dir else ev / "release" / self.version
        self.state_path = self.base / "state.json"
        self.state = self.load()
        if self.state.get("steps") and release_reuse.record_modes(self.state) != self.release_modes:
            raise SystemExit("release: tier selection differs from retained release state; use a new "
                             "--state-dir to preserve the previous artifacts and qualification")
        self.state["release_modes"] = list(self.release_modes)
        # A release packed as the one combined wheel (0.8.20 and earlier) is
        # not resumable: the combined layout is gone.
        redo = set((getattr(args, "redo", "") or "").split(","))
        if self.state.get("linux_layout") == "combined" and "linux-pack" not in redo:
            raise SystemExit("release: this release packed the combined Linux wheel, which the release no "
                             "longer builds; --redo linux-pack to repack it as the split packages")
        (self.STEPS, self.PIPELINE_OF, self.NEEDS, self.RESOURCE, self.AFTER, self.PIPELINES) = (
            [t[0] for t in STEP_TABLE], PIPELINE_OF, NEEDS, RESOURCE, AFTER, PIPELINES)
        # THE CORE VERIFY SETTLES BEFORE ANY PUBLISH (CoreVerifyColumns). identity-admit waits for every column (the
        # CPU column in identity-cpu, the Apple column in gate-apple, the GPU columns in the gate steps); every publish
        # waits for it, and gate-apple and identity-cpu run the core verify on a device, so they join the
        # no-lane-after-publish guard.
        self.AFTER = {k: list(v) for k, v in AFTER.items()}
        self.AFTER["identity-admit"] = ["gate-nvidia", "gate-amd", "gate-apple", "identity-cpu"]
        # THE CPU COLUMN FIRST (Andrew 2026-11-07; AGENTS.md "The CPU column is required"): it runs on this machine,
        # so nothing is rented until it passed: a frozen source whose references are not its own CPU digests holds
        # the release (identity-cpu) before the bill.
        self.NEEDS = dict(self.NEEDS, **{"gate-boxes": list(dict.fromkeys(self.NEEDS["gate-boxes"] + ["identity-cpu"]))})
        for publish in PUBLISH_STEPS:
            self.AFTER[publish] = list(dict.fromkeys(self.AFTER.get(publish, []) + [
                "gate-apple", "identity-cpu", "identity-admit"]))
        if self.hopper_required():
            # a held Hopper box (or the rented route): its column gates publish-nvidia as before
            # from self.NEEDS, not the module table: keep what is added above (gate-boxes needs identity-cpu)
            self.NEEDS = dict(self.NEEDS, **{"publish-nvidia": self.NEEDS["publish-nvidia"] + ["gpu-column-nvidia-hopper"]})
        # the rehearsal follows the per-run graph: it waits for whatever a publish needs or waits for
        needs, after = wire_rehearsal(self.NEEDS, self.AFTER)
        self.NEEDS = self.NEEDS if needs == self.NEEDS else needs   # unchanged graph: the module's own tables
        self.AFTER = self.AFTER if after == self.AFTER else after
        self.runner = runner
        self._linux_merged = None
        if getattr(args, "build_backend", None) is None:
            args.build_backend = default_build_backend(self.commit)
        if args.build_backend in RENTED_BUILD_BACKENDS and "cross-compile" not in self.NEEDS["linux-builds"]:
            # a rented backend rents inside linux-builds: nothing is rented before the free cross-compile passes
            self.NEEDS = dict(self.NEEDS, **{"linux-builds": self.NEEDS["linux-builds"] + ["cross-compile"]})
        elif args.build_backend not in RENTED_BUILD_BACKENDS:
            # ON GITHUB THE BUILDS ARE THE COMPILE CHECK (lane xcc-retire-1, 2026-11-27): cross-compile is not run
            # (step_cross_compile) and linux-wait waits for the legs alone
            self.NEEDS = dict(self.NEEDS, **{"linux-wait": [n for n in self.NEEDS["linux-wait"] if n != "cross-compile"]})
        self.dry = args.dry_run
        self.readonly = bool(getattr(args, "status", False) or getattr(args, "report", False))
        self.commands_shown = 0
        self.evidence = ev
        self._plan = None
        self._overlay = None
        self._tooling = None
        self._leg_env = None
        self._ledger = None
        self._lock = threading.RLock()
        self._out = threading.Lock()
        self._tl = threading.local()
        self.errors, self.blocked_by = {}, {}

    # state
    def load(self):
        try:
            return json.loads(self.state_path.read_text())
        except (OSError, ValueError):
            return {"version": self.version, "commit": None, "steps": {}}

    def save(self):
        if self.dry or self.readonly:
            return
        with self._lock:
            self.base.mkdir(parents=True, exist_ok=True)
            release_reuse.atomic_write_text(self.state_path, json.dumps(self.state, indent=2, sort_keys=True) + "\n")

    def head(self):
        return git("rev-parse", "HEAD")

    def head_of(self, checkout):
        return self.head() if Path(checkout) == ROOT else git_at(checkout, "rev-parse", "HEAD")

    @property
    def commit(self):
        """THE SOURCE COMMIT: pinned at freeze, HEAD only before the first freeze."""
        return self.state.get("commit") or self.head()

    @property
    def linux_merged(self):
        """Whether the source's Linux sets build the merged layout (cpu-box route env)."""
        if self._linux_merged is None:
            self._linux_merged = release_github_build.commit_merged(self.commit, source_layout_env())
        return self._linux_merged

    @property
    def tooling_commit(self):
        return self.head()

    @property
    def rel(self):
        return self.base / self.commit[:12]

    def mark(self, step, **data):
        with self._lock:
            self.state["steps"][step] = dict(done=True, commit=self.state.get("commit"), at=now(),
                                             tooling_commit=git_at(ROOT, "rev-parse", "HEAD"), **data)
            self.state.setdefault("failures", {}).pop(step, None)
            self.save()

    def fail(self, step, exc, held=False):
        with self._lock:
            self.errors[step] = str(exc)
            self.state.setdefault("failures", {})[step] = dict(at=now(), commit=self.state.get("commit"),
                                                              error=str(exc), held=held)
            self.save()

    def recorded(self, step):
        rec = self.state["steps"].get(step)
        return rec if rec and rec.get("done") and rec.get("commit") == self.state.get("commit") else None

    def published_platforms(self):
        return [self.PIPELINES[p]["platform"] for p in self.PIPELINES if self.recorded(self.PIPELINES[p]["publish"])]

    def skip_recorded(self, step, rec):
        if step not in self.SKIP_IF_RECORDED:
            return False
        if step in ("finish-line", "published", "record") and "platforms" in rec:
            return sorted(rec["platforms"]) == sorted(self.published_platforms())
        return True

    # execution
    def say(self, msg):
        tag = getattr(self._tl, "tag", "")
        with self._out:
            if tag:
                msg = "\n".join(f"[{tag}] {line}" for line in (str(msg).splitlines() or [""]))
            try:
                print(msg, flush=True)
            except (OSError, ValueError):
                # A disconnected controller terminal (EIO, a closed pipe): the step logs and the state carry
                # everything, so the run goes on instead of crashing the step that printed (2026-11-05).
                pass

    def sleep(self, seconds):
        if not self.dry:
            time.sleep(seconds)

    def run(self, cmd, env=None, log=None, cwd=None):
        """Run one command to completion; its output teed to `log` when given."""
        env = {"MOJOLEARN_RELEASE_MODES": " ".join(self.release_modes), **(env or {})}
        shown = " ".join(shlex.quote(str(c)) for c in cmd)
        extra = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in (env or {}).items())
        where = f"(in {cwd}) " if cwd and Path(cwd) != ROOT else ""
        self.say(f"  $ {where}{extra + ' ' if extra else ''}{shown}")
        self.commands_shown += 1
        if self.dry:
            return 0
        if self.runner:
            return self.runner(cmd, env, log)
        full_env = dict(os.environ, **(env or {}))
        if log:
            Path(log).parent.mkdir(parents=True, exist_ok=True)
            with open(log, "w") as fh:
                proc = subprocess.Popen([str(c) for c in cmd], cwd=cwd or ROOT, env=full_env,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                for line in proc.stdout:
                    self.say("    " + line.rstrip("\n"))
                    fh.write(line)
                return proc.wait()
        return subprocess.run([str(c) for c in cmd], cwd=cwd or ROOT, env=full_env).returncode

    def must(self, cmd, env=None, log=None, what=None, cwd=None):
        rc = self.run(cmd, env, log, cwd=cwd)
        if rc != 0:
            raise StepFailed(f"{what or cmd[0]} exited {rc}" + (f"; log {log}" if log else ""))

    def spawn(self, cmd, env):
        env = dict(env, MOJOLEARN_RELEASE_MODES=" ".join(self.release_modes))
        if self.runner:
            return self.runner(cmd, env, None, detach=True)
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                start_new_session=True)
        return proc.pid

    # ------------------------------------------------------------ source and tooling
    def source_checkout(self, create=True):
        """Where the steps that read the SOURCE run: this checkout when its HEAD
        is the source commit, else --source-checkout, else a detached worktree
        of the source commit under <version>/source/<commit12>/ (made once).

        Made atomically and single-flight: the pipelines run concurrently and
        two of them once asked for it in the same second, one reading the half
        checked-out tree (0.8.66). The worktree is added at a temporary sibling
        `<commit12>.tmp-<pid>`, verified, then moved to its final path, under a
        thread lock (this process) and an fcntl lock beside the path (other
        processes). A final path made earlier is verified (HEAD at the commit,
        no tracked change) before it is used; a wrong one is refused."""
        c = self.commit
        if getattr(self.args, "source_checkout", ""):
            p = Path(self.args.source_checkout).expanduser().resolve()
            if not self.dry and not self.readonly and git_at(p, "rev-parse", "HEAD") != c:
                raise StepFailed(f"--source-checkout {p} is not at the source commit {c}")
            return p
        if self.head_of(ROOT) == c and self._source_problem(ROOT, c) is None:
            # a lean (sparse) ROOT is not a complete source tree: fall through to the dedicated worktree
            return ROOT
        p = self.base / "source" / c[:12]
        if self.dry or self.readonly or not create:
            if (p / ".git").exists() and not self.readonly and git_at(p, "rev-parse", "HEAD") != c:
                raise StepFailed(f"the source checkout {p} is not at {c}; remove it (git worktree remove) and rerun")
            return p
        lock = self.__dict__.setdefault("_source_lock", threading.Lock())
        with lock:
            if self.__dict__.get("_source_ready") == (p, c):
                return p
            p.parent.mkdir(parents=True, exist_ok=True)
            import fcntl
            with open(p.parent / f".{p.name}.lock", "a+") as fh:
                fcntl.flock(fh, fcntl.LOCK_EX)
                try:
                    self._sweep_source_tmp(p)
                    if p.exists():
                        self._verify_source(p, c)
                    else:
                        self._add_source(p, c)
                finally:
                    fcntl.flock(fh, fcntl.LOCK_UN)
            self._source_ready = (p, c)
        return p

    @staticmethod
    def _source_problem(p, c):
        """Why the tree at P is not a complete checkout of C, or None."""
        if not (Path(p) / ".git").exists():
            return "it is not a git worktree"
        head = git_at(p, "rev-parse", "HEAD")
        if head != c:
            return f"its HEAD is {head or '(unreadable)'}"
        dirty = git_at(p, "status", "--porcelain", "--untracked-files=no")
        if dirty is None:
            return "git status failed in it"
        # The identity records' own outputs (2026-12-01, round 17): a staged record running from this checkout
        # (the Apple column on the laptop) writes INDEX.tsv and the auto verification page here as each stage
        # lands; that made every other column's record on the same commit refuse. Those two paths are record
        # outputs, not source; any other tracked change still refuses.
        RECORD_OUTPUTS = ("verification/records/identity/INDEX.tsv", "docs/verification/latest/auto/")
        dirty = "\n".join(l for l in dirty.splitlines() if not l.split(None, 1)[-1].startswith(RECORD_OUTPUTS))
        if dirty:
            return "it has tracked changes (a partial or edited checkout): " + dirty.splitlines()[0]
        # A sparse worktree (lean_worktree.sh excludes bench/results) is clean by git status but lacks the
        # checked-in verification CTR models that pack_wheel stages (2026-11-12: the wave-9 measurement build
        # packed 56/56 bindings and then refused on the missing models).
        if git_at(p, "config", "--get", "core.sparseCheckout") == "true":
            patterns = git_at(p, "sparse-checkout", "list") or ""
            if patterns.strip() and patterns.strip() != "/*":
                return "it is a sparse checkout (" + patterns.strip().splitlines()[-1] + ")"
        if not (Path(p) / "verification/records/identity").is_dir():
            return "it lacks verification/records/identity (the verification CTR models the pack stages)"
        return None

    def _verify_source(self, p, c):
        why = self._source_problem(p, c)
        if why:
            raise StepFailed(f"the source checkout {p} is not a clean checkout of {c}: {why}; "
                             f"remove it (git worktree remove --force {p}) and rerun")

    def _add_source(self, p, c):
        tmp = p.parent / f"{p.name}.tmp-{os.getpid()}"
        self.say(f"  source checkout: a detached worktree of {c[:12]} at {p} (the tooling runs from {ROOT})")
        rc = subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", str(tmp), c],
                            capture_output=True, text=True)
        if rc.returncode != 0:
            self._drop_worktree(tmp)
            raise StepFailed(f"could not add a worktree of {c} at {tmp}: {rc.stderr.strip()}")
        # The new worktree inherits ROOT's sparse-checkout patterns when ROOT is a lean worktree; the source
        # tree must be the whole commit (bench/results holds the verification CTR models the pack stages).
        # The patterns are per worktree (extensions.worktreeConfig), so widening them touches no other tree.
        # `sparse-checkout disable` is per worktree here (extensions.worktreeConfig) and idempotent on a full
        # tree; the first form of this fix (rewriting the pattern file) left the 1a1ec7a07aae source sparse.
        rc = subprocess.run(["git", "-C", str(tmp), "sparse-checkout", "disable"], capture_output=True, text=True)
        if rc.returncode != 0:
            self._drop_worktree(tmp)
            raise StepFailed(f"could not widen the sparse worktree of {c} at {tmp}: {rc.stderr.strip()}")
        why = self._source_problem(tmp, c)
        if why:
            self._drop_worktree(tmp)
            raise StepFailed(f"the new worktree of {c} at {tmp} is incomplete: {why}")
        rc = subprocess.run(["git", "-C", str(ROOT), "worktree", "move", str(tmp), str(p)],
                            capture_output=True, text=True)
        if rc.returncode != 0:
            self._drop_worktree(tmp)
            raise StepFailed(f"could not move the worktree {tmp} to {p}: {rc.stderr.strip()}")

    @staticmethod
    def _drop_worktree(tree):
        """Remove a worktree of ROOT and its registration (targeted, so other
        sessions' missing worktrees are not pruned)."""
        tree = Path(tree)
        subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force", str(tree)],
                       capture_output=True, text=True)
        shutil.rmtree(tree, ignore_errors=True)
        common = git_at(ROOT, "rev-parse", "--git-common-dir")
        admin = (ROOT / common if common else ROOT / ".git") / "worktrees"
        for gitdir in admin.glob("*/gitdir") if admin.is_dir() else []:
            try:
                if Path(gitdir.read_text().strip()).parent in (tree, tree.resolve()):
                    shutil.rmtree(gitdir.parent, ignore_errors=True)
            except OSError:
                continue

    def _sweep_source_tmp(self, p):
        """Remove leftover `<commit12>.tmp-<pid>` trees beside P. Called under
        the file lock, so no live process is making one."""
        for tmp in sorted(p.parent.glob(f"{p.name}.tmp-*")):
            self.say(f"  source checkout: removing the leftover {tmp}")
            self._drop_worktree(tmp)

    @property
    def src(self):
        return self.source_checkout()

    def overlay(self):
        """The route overlay manifest: the tooling copy of each box-side tool
        that differs from the source commit's (tools/release_tooling.py)."""
        with self._lock:
            if self._overlay is None:
                try:
                    self._overlay = release_tooling.overlay_manifest(ROOT, self.tooling_commit, self.commit)
                except release_tooling.OverlayRefused as exc:
                    raise StepFailed(str(exc))
            return self._overlay

    def builders_override(self):
        """The binding-identity builders the box runs from the tooling checkout
        (the route overlay; tools/release_linux_build.sh overlays the same
        builder from this checkout on the cpu-box route)."""
        return release_tooling.effective_builders(self.overlay())

    def tooling(self):
        """The build tooling that runs: its commit, its digest (None when a
        tooling file is uncommitted, so nothing built with it is reused across
        freezes), the files and the uncommitted ones."""
        with self._lock:
            if self._tooling is None:
                commit = self.tooling_commit
                digest, rows = release_tooling.tooling_digest(ROOT, commit)
                dirty = release_tooling.dirty(ROOT, release_tooling.BUILD_TOOLING)
                self._tooling = dict(commit=commit, digest=None if dirty else digest, files=rows, dirty=dirty)
            return self._tooling

    def leg_env(self):
        """The environment every build leg gets: the source checkout its
        inventory is compared with, and the route overlay when there is one
        (the tarball is written once per overlay digest and never rewritten)."""
        with self._lock:
            if self._leg_env is None:
                env = {"MOJOLEARN_SOURCE_CHECKOUT": str(self.source_checkout(create=not self.dry))}
                m = self.overlay()
                if m["files"] and self.args.build_backend not in SELF_OVERLAID:
                    if self.dry:
                        env.update(MOJOLEARN_ROUTE_OVERLAY="<route-overlay.tgz of " + ", ".join(sorted(m["files"])) + ">",
                                   MOJOLEARN_ROUTE_OVERLAY_SHA256="<sha256>")
                    else:
                        dest = self.rel / "legs" / "route-overlay" / m["digest"][:16]
                        doc = read_json(dest / "route-overlay.json")
                        tgz = dest / "route-overlay.tgz"
                        if doc and doc.get("digest") == m["digest"] and tgz.is_file() \
                                and sha256(tgz) == doc.get("tarball_sha256"):
                            digest = doc["tarball_sha256"]
                        else:
                            try:
                                tgz, digest = release_tooling.write_overlay(ROOT, m, dest)
                            except release_tooling.OverlayRefused as exc:
                                raise StepFailed(str(exc))
                        env.update(MOJOLEARN_ROUTE_OVERLAY=str(tgz), MOJOLEARN_ROUTE_OVERLAY_SHA256=digest)
                self._leg_env = env
            return dict(self._leg_env)

    def set_identity(self, vendor, arch):
        try:
            plan = self.plan()
            return release_reuse.set_identity(plan, vendor, arch) if plan else None
        except (Exception, SystemExit):
            return None

    def leg_provenance(self, leg):
        """What a build leg is, recorded at launch: both commits, the tooling
        digest, the route overlay, and the set identity it was asked for."""
        try:
            t = self.tooling()
        except (Exception, SystemExit):
            t = dict(commit=None, digest=None, dirty=[])
        try:
            m = self.overlay() if self.args.build_backend not in SELF_OVERLAID else None
        except (Exception, SystemExit):
            m = None
        return dict(schema="mojolearn.release-leg-provenance.v1", leg=leg.name, vendor=leg.vendor, arch=leg.arch,
                    source_commit=self.commit, tooling_commit=t["commit"], tooling_digest=t["digest"],
                    tooling_dirty=t["dirty"], overlay=m if m and m.get("files") else None,
                    route_overlay_env={k: v for k, v in leg.env.items() if k.startswith("MOJOLEARN_ROUTE_OVERLAY")},
                    set_identity=self.set_identity(leg.vendor, leg.arch), backend=self.args.build_backend,
                    release_build=str(leg.release_build), out_dir=str(leg.out_dir), log=str(leg.log),
                    exit_file=str(leg.exit_file))

    def ledger(self):
        """The PASS ledger: R2 for a real run (not a dry run, not a test's
        injected runner, not a --state-dir run), always the local mirror."""
        with self._lock:
            if self._ledger is None:
                if self.args.state_dir:
                    local = Path(self.args.state_dir) / "ledger"
                    self._ledger = release_ledger.Ledger(local, None, say=self.say)
                elif self.runner is None and not self.dry:
                    self._ledger = release_ledger.Ledger.open(self.evidence, say=self.say)
                else:
                    self._ledger = release_ledger.Ledger(self.evidence / "release" / "ledger", None, say=self.say)
                if self.readonly:
                    self._ledger.cache = False
            return self._ledger

    def ledger_put(self, key, entry):
        if self.dry or self.readonly:
            return None
        try:
            return self.ledger().put(key, dict(entry, recorded_at=now()))
        except Exception as exc:  # the ledger is an index; its failure costs a rerun, never a release
            self.say(f"  ledger: could not record {key} ({type(exc).__name__}: {exc})")
            return None

    def waived(self, verdict):
        """Apply the owner's explicit waiver (--owner-waiver): blocked rows whose requirement
        id starts with a waived prefix are reported WAIVED and logged in the release state;
        everything else still blocks. Andrew 2026-10-25: 0.8.57 ships on identity plus the
        light installed gate; runtime-per-vendor, multi-GPU, coverage and adapter rows are owed."""
        ready, reasons = verdict
        path = getattr(self.args, "owner_waiver", None)
        if ready or not path:
            return verdict
        waiver = json.loads(Path(path).read_text())
        prefixes = tuple(waiver["prefixes"])
        kept = [r for r in reasons if not r.split(":", 1)[0].startswith(prefixes)]
        waived = [r.split(":", 1)[0] for r in reasons if r.split(":", 1)[0].startswith(prefixes)]
        for name in waived:
            self.say("   WAIVED " + name + " (" + waiver["approved_by"] + ": " + waiver["reason"] + ")")
        if not self.dry:
            self.state.setdefault("owner_waivers", []).append(dict(
                file=str(path), sha256=sha256(Path(path)), approved_by=waiver["approved_by"],
                reason=waiver["reason"], waived=sorted(waived), at=now()))
        return not kept, kept

    def ledger_on(self):
        """Whether the requirements ledger runs at all.

        Off for every release since 2026-12-08 (single() is always true: the core verify's admission is the one
        verification). The ledger's reuse decisions are never used: what a release reuses is decided by the binding
        identities and the families (tools/release_reuse.py, tools/release_families.py; AGENTS.md part 4, Andrew
        2026-11-28), so there is no dependency analysis (readiness), no retained-producer reconstruction, no ledger
        evaluation in linux-builds, the gates, testpypi-rehearsal, publish or record; they read the plain facts
        (frozen commit, wheel sha256s, identity-admit's record). Partial release-like objects without single()
        (tests) keep it (the module's ledger_on)."""
        return ledger_on(self)

    LEDGER_OFF = "skipped (reuse is decided by the families, not the requirements ledger)"

    def readiness(self):
        """One persistent readiness ledger across freezes of this version."""
        return release_requirements.RequirementsLedger(self.base / "requirements.json")

    DRY_READINESS = "not evaluated in a dry run: the readiness analysis runs dependency workers"

    def readiness_manifest(self):
        # A dry run is read-only and prints the plan: the frozen dependency analysis (release_requirements ->
        # release_requirement_dependencies.expand_catalog) clones the tracked tree and runs snapshot workers,
        # which took the two dry-run tests in tools/test_release.py past their 600 s timeout. Never run it here.
        if self.dry:
            raise StepFailed(self.DRY_READINESS)
        configuration = dict(self.readiness().read().get("configuration", {}))
        configuration_path = getattr(self.args, "requirements_configuration", None)
        if configuration_path:
            supplied = json.loads(Path(configuration_path).read_text())
            if not isinstance(supplied, dict):
                raise ValueError("requirements configuration must be a JSON object")
            configuration = release_requirements.merge_configuration(configuration, supplied)
        configuration.update(release_modes=list(self.release_modes),
                             build_flags=release_requirements.build_flags())
        # runtime-<vendor> (tools/release_installed_evidence.py) runs the frozen source's own tests against
        # the installed wheels: the test revision is the frozen source unless a configuration names another.
        # 0.8.64: no configuration ever supplied it, so every runtime row was "missing input" for good.
        configuration.setdefault("runtime_test_source_revision", self.commit)
        context = dict(configuration.get("dependency_context", {}))
        apple_toolchain = release_reuse.darwin_toolchain()
        if apple_toolchain is not None:
            context["apple_toolchain"] = apple_toolchain
        configuration["dependency_context"] = context
        for vendor in GATE_VENDORS:
            configuration.pop("artifacts:" + vendor, None)
            try:
                identity = self.candidate_gate_identity(vendor)
                # Source revision is provenance, not an invalidation input.
                configuration["artifacts:" + vendor] = identity["wheels"]
            except (StepFailed, OSError, ValueError, KeyError, zipfile.BadZipFile):
                pass
        try:
            configuration.pop("artifacts:apple", None)
            wheel = self.macos_wheel()
            if wheel and Path(wheel).is_file():
                configuration["artifacts:apple"] = {Path(wheel).name: sha256(wheel)}
        except (StepFailed, OSError, ValueError):
            pass
        # One publication controller checks the same frozen inputs for every
        # split wheel. Reuse that source analysis; any candidate wheel hash,
        # configuration, freeze, tooling commit or catalog change invalidates it.
        key = (self.commit, self.tooling_commit, sha256(ROOT / 'tools/release_requirements.json'),
               json.dumps(configuration, sort_keys=True))
        cached = getattr(self, '_readiness_manifest_cache', None)
        if cached is None or cached[0] != key:
            manifest = release_requirements.requirements(ROOT, self.commit, self.version,
                                                        configuration=configuration)
            presence = self.optional_native_presence(manifest, context)
            if presence:
                # Re-expand with the derived layout contract; the frozen
                # analyzer accepts it only for source-proven optional loaders.
                configuration["dependency_context"] = dict(context, optional_native_files=presence)
                manifest = release_requirements.requirements(ROOT, self.commit, self.version,
                                                            configuration=configuration)
            self._readiness_manifest_cache = (key, manifest)
        return json.loads(json.dumps(self._readiness_manifest_cache[1]))

    UNMAPPED_BINDING = "no native binding context mapped for binding: "

    def optional_native_presence(self, manifest, context):
        """{target: {binding: present}} for unmapped bindings, read from the candidate wheels.

        An optional native file (one the frozen loader connects only when it is
        installed, e.g. the fast tokenizer an identical-only release does not
        ship) leaves every identity unit unresolved until its presence in the
        shipped layout is stated. That is a fact of the candidate artifacts, so
        it is read from their file lists: the macOS wheel for osx-arm64, the
        packed Linux wheels for linux-64. A target whose artifacts are not all
        present gets no contract, and an explicit configuration always wins.
        """
        names = sorted({item[len(self.UNMAPPED_BINDING):] for wanted in manifest["requirements"].values()
                        for item in wanted.get("missing_inputs", []) if item.startswith(self.UNMAPPED_BINDING)})
        if not names:
            return None
        listings = {}
        try:
            wheel = self.macos_wheel()
            if wheel and Path(wheel).is_file():
                with zipfile.ZipFile(wheel) as z:
                    listings["osx-arm64"] = {Path(n).name for n in z.namelist()}
        except (OSError, zipfile.BadZipFile, StepFailed):
            pass
        try:
            finals = [self.split_final(p) for p in SPLIT_PACKAGES if p != "linux-meta"]
            if finals and all(f and Path(f).is_file() for f in finals):
                members = set()
                for final in finals:
                    with zipfile.ZipFile(final) as z:
                        members |= {Path(n).name for n in z.namelist()}
                listings["linux-64"] = members
        except (OSError, zipfile.BadZipFile, StepFailed):
            pass
        declared = context.get("optional_native_files", {})
        presence = {}
        for target, members in listings.items():
            row = dict(declared.get(target, {}))
            for name in names:
                row.setdefault(name, name + ".so" in members)
            presence[target] = row
        return presence if presence != {t: declared.get(t) for t in presence} else None

    def evidence_root(self):
        """Retained-producer admission reports for this freeze (release_requirements_retained)."""
        return self.rel / "ledger-evidence"

    def macos_bincache(self):
        return self.rel / "macos-bincache"

    def mac_cache(self):
        """The one Mac cache (tools/bincache.py mac_cache_dir: MOJOLEARN_BINCACHE_DIR in this
        process's environment, else ~/mojolearn-evidence/bincache-mac). tools/development_build.py
        (--layout release, the macOS default) compiles every merged macOS group of a commit into it;
        step_macos_build seeds from it first and copies what it built back into it."""
        sys.path.insert(0, str(ROOT / "tools"))
        import bincache
        return bincache.mac_cache_dir(os.environ)

    def macos_bincache_seeds(self):
        """The one Mac cache, then every earlier release's macOS cache, newest first (read only;
        archives are copied)."""
        mine = self.macos_bincache().resolve()
        found = [d for d in self.base.parent.glob("*/*/macos-bincache")
                 if d.is_dir() and d.resolve() != mine and any(d.glob("*.tar.gz"))]
        found = sorted(found, key=lambda d: d.stat().st_mtime, reverse=True)
        shared = self.mac_cache()
        if shared.is_dir() and shared.resolve() != mine and any(shared.glob("*.tar.gz")):
            found = [shared] + [d for d in found if d.resolve() != shared.resolve()]
        return found

    def macos_cache_plan(self, env, src=None):
        """One line per merged macOS group, before anything compiles: `hit (<cache>)`
        or `compile: <reason>` (tools/bincache.py explain in the frozen tree, under
        the build's environment). Empty when that tree's bincache has no explain."""
        src = src or self.src
        tool = src / "tools" / "bincache.py"
        if not tool.is_file() or "def cmd_explain" not in tool.read_text(errors="replace"):
            return []
        base = dict(os.environ, **env)
        out = []
        modes = [m for m in self.release_modes] + (["host"] if env.get("MOJOLEARN_PACKAGE_BYTE_LM") == "1" else [])
        sys.path.insert(0, str(ROOT / "tools"))
        import bincache
        import concurrent.futures
        # PARALLEL (2026-11-08): every `explain` is read-only (it compiles and writes nothing) and the groups are
        # independent, so the plans and the per-group explains run across every core; the lines keep the serial
        # order (mode, then the merged plan's group order). Each worker is one short subprocess (~1 s, small memory).
        workers = max(1, os.cpu_count() or 1)

        def plan_of(mode):
            return subprocess.run([PY, str(src / "tools" / "merged_bindings.py"), "plan", "--dir", mode,
                                   "--platform", "darwin", "--byte-lm", env.get("MOJOLEARN_PACKAGE_BYTE_LM", "1")],
                                  cwd=src, capture_output=True, text=True).stdout

        def explain(job):
            mode, stem, kind, genv = job
            r = subprocess.run([PY, str(tool), "explain", "./bindings/merged_build.sh", kind, "--group", stem],
                               cwd=src, env=genv, capture_output=True, text=True)
            line = (r.stdout.strip().splitlines() or [r.stderr.strip()[-200:]])[-1]
            return f"macos {mode}/{stem}: {line}"

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = []
            for mode, text in zip(modes, pool.map(plan_of, modes)):
                for row in text.splitlines():
                    stem = row.split()[0]
                    # The per-group environment of build_release_wheel.sh, shared with
                    # tools/development_build.py --layout release so both key alike.
                    kind, output, genv = bincache.macos_merged_group(base, mode, stem)
                    jobs.append((mode, stem, kind, genv))
            out.extend(pool.map(explain, jobs))
        return out

    def retained_producers(self):
        """(adapter, producer paths) of this freeze's retained outputs that never wrote the
        ledger: the macOS release build (its binary cache and log; the cache of a build
        made before step_macos_build kept one is named by MOJOLEARN_BINCACHE_DIR) and the
        Apple installed-adapter smoke of the macOS wheel (gate-apple)."""
        out = []
        wheel = self.macos_wheel()
        log = self.rel / "macos-build.log"
        caches = [self.macos_bincache()] + ([Path(os.environ["MOJOLEARN_BINCACHE_DIR"])]
                                            if os.environ.get("MOJOLEARN_BINCACHE_DIR") else [])
        cache = next((c for c in caches if (c / "provenance" / "provenance.tsv").is_file()), None)
        if wheel and log.is_file() and cache is not None:
            out.append(("macos-release-build", dict(wheel=str(wheel), log=str(log), cache=str(cache))))
        if wheel and (self.apple_adapters_out() / "wheel.json").is_file():
            out.append(("apple-gate-adapters", dict(adapters=str(self.apple_adapters_out()), wheel=str(wheel))))
        # The NVIDIA and AMD candidate gates (adapters-<vendor>): every gate directory of this freeze
        # that holds a report; the adapter admits only a PASS for the ledger's qualified wheels.
        # 0.8.64: these PASSED on the boxes and still blocked publication because nothing named them here.
        for vendor in GATE_VENDORS:
            for directory in sorted((self.rel / f"gate-{vendor}").glob("*/")):
                if (directory / "gate-smoke.json").is_file() and (directory / "adapter-smoke").is_dir():
                    out.append(("gate-adapters", dict(gate=str(directory))))
        # runtime-<vendor>: the installed-runtime qualifier the gate job runs after its smoke (a passed run only;
        # the adapter re-derives the counts from the raw junit and the qualifier receipt).
        for vendor in GATE_VENDORS:
            for report in sorted((self.rel / f"gate-{vendor}").glob(f"*/runtime-{vendor}/runtime-report.json")):
                out.append(("installed-runtime", dict(report=str(report))))
        # runtime-cpu: the same producer with --vendor cpu, run by the NVIDIA gate job beside runtime-nvidia
        # (GATE_RUNTIME_CPU); runtime-apple: the Mac's gate-apple step (step_gate_apple).
        for report in sorted((self.rel / "gate-nvidia").glob("*/runtime-cpu/runtime-report.json")):
            out.append(("installed-runtime", dict(report=str(report))))
        if (self.apple_runtime_out() / "runtime-report.json").is_file():
            out.append(("installed-runtime", dict(report=str(self.apple_runtime_out() / "runtime-report.json"))))
        # The Linux release legs (compile-<vendor>/runtime, compile-<vendor>/adapters/<arch>, compile-cpu/runtime
        # on the host leg): a leg built in this freeze, or the earlier freeze's leg a <leg>.reused.json names.
        for directory in self.retained_leg_dirs():
            out.append(("linux-release-leg", dict(leg=str(directory))))
        return out

    def retained_leg_dirs(self):
        """Leg directories whose build this freeze ships: built here (legs/<leg>/ with its .provenance.json
        and .exit beside it) or reused byte for byte from an earlier freeze (legs/<leg>.reused.json names
        that freeze's provenance file; the leg directory sits beside it)."""
        legs = self.rel / "legs"
        found = []
        for provenance in sorted(legs.glob("*.provenance.json")):
            name = provenance.name[:-len(".provenance.json")]
            if (legs / name).is_dir() and (legs / (name + ".exit")).is_file():
                found.append(legs / name)
        for reused in sorted(legs.glob("*.reused.json")):
            doc = read_json(reused) or {}
            name = reused.name[:-len(".reused.json")]
            source = Path(str(doc.get("provenance") or ""))
            leg = source.parent / name
            if (doc.get("leg") == name and source.is_file() and leg.is_dir()
                    and (source.parent / (name + ".exit")).is_file() and leg not in found):
                found.append(leg)
        return found

    def readiness_status(self, write=False):
        manifest = self.readiness_manifest()
        ledger = self.readiness()
        import release_requirements_retained as retained
        if write:
            ledger.sync(manifest)
            # Evidence that already exists (the committed identity table
            # admission) is admitted before any gate reads the ledger, so
            # verified work is never rerun or waived (Andrew, 2026-10-31).
            _, notes = retained.admit_existing_evidence(ROOT, ledger, self.commit, self.evidence_root(),
                                                        producers=self.retained_producers(), say=self.say)
            for note in notes:
                self.say("  ledger evidence: " + note)
            return ledger.sync(manifest)
        # Read-only (--status, --dry-run, the gate's plan): nothing persistent
        # is written. Reports already kept for this freeze are reused; the rest
        # are prepared in scratch and evaluated in memory with the ledger.
        doc = ledger.read()
        doc.update(json.loads(json.dumps(manifest)))
        with retained.scratch_root() as scratch:
            reports, notes = retained.retained_reports(ROOT, doc, self.commit, Path(scratch),
                                                       prepared=self.evidence_root(),
                                                       producers=self.retained_producers(), say=self.say)
            attempts = retained.retained_attempts(reports, notes)
            for note in notes:
                self.say("   ledger evidence: " + note)
            return ledger._evaluate(retained.with_attempts(doc, attempts))

    def record_candidate_requirement(self, vendor, run_id, executed=False):
        if run_id is None:
            return
        import release_requirement_receipts as receipts
        ledger = self.readiness()
        run = next(row for row in ledger.read()["runs"] if row["id"] == run_id)
        report = self.gate_out(vendor) / "gate-smoke.json"
        provenance_path = report.parent / "producer-inputs.json"
        if executed:
            # Only the controller that actually launched this begun run writes
            # this stamp. A legacy report cannot acquire current inputs by fiat.
            write_json(provenance_path, dict(schema=receipts.PROVENANCE_SCHEMA, requirement_id="candidate-" + vendor,
                       kind="candidate", source_revision=run["source_revision"], input_fingerprint=run["fingerprint"],
                       report_sha256=sha256(report), run_id=run_id))
        try:
            receipt = receipts.candidate_gate_receipt("candidate-" + vendor,
                         dict(run["manifest"], inputs=run["inputs"]), report,
                         self.candidate_gate_identity(vendor), read_json(provenance_path))
        except ValueError as error:
            raise StepFailed("candidate evidence needs provenance/coverage reconciliation; no automatic rerun: "
                             + str(error)) from error
        counts = receipts.coverage_summary(receipt)
        ledger.record(run_id, "passed", [report, provenance_path],
                      "candidate producer passed all required coverage IDs", 0, receipt=receipt, **counts)

    def begin_compile_requirements(self, leg):
        """Persist exact inputs before a fresh release leg starts, never on reuse."""
        import release_compile_evidence as compile_evidence
        source_tool = file_at(self.commit, "tools/release_compile_evidence.py") or ""
        if compile_evidence.CAPTURE_SCHEMA not in source_tool:
            raise StepFailed("frozen Linux build producer lacks before-build provenance capture; "
                             "reconcile retained evidence before launching another build")
        ledger = self.readiness()
        ledger.sync(self.readiness_manifest())
        requirements = ledger.read()["requirements"]
        selected = {name: wanted for name, wanted in requirements.items()
                    if compile_evidence.belongs_to_leg(wanted, leg.vendor, leg.arch)}
        if not selected:
            raise StepFailed("no supported declared compile requirements for " + leg.name + "; no build launched")
        if getattr(leg, "compile_provider_retry", False):
            # An explicitly recognized provisioning refusal did not reach the
            # compiler. Continue that same begun attempt on the next provider;
            # never use this path for an ordinary compile failure or rerun.
            if any((leg.release_build / "build" / name).exists()
                   for name in ("compile-inputs.json", "build-provenance.json")):
                self.record_compile_failure(leg)
                raise StepFailed("provider retry reached build preparation/execution; reconcile its original outcome")
            prior = (read_json(leg.provenance_file) or {}).get("compile_requirements", {})
            document = ledger.read()
            completed = {row["run_id"] for row in document["attempts"]}
            active = {row["id"]: row for row in document["runs"] if row["id"] not in completed}
            active_selected = {row["requirement"] for row in active.values() if row["requirement"] in selected}
            if (prior.get("schema") != compile_evidence.LAUNCH_SCHEMA or not prior.get("runs")
                    or prior.get("selected") != sorted(selected)
                    or set(prior["runs"]) != active_selected):
                raise StepFailed("provider retry lacks the original compile launch; reconcile before relaunch")
            for name, saved in prior.get("runs", {}).items():
                run = active.get(saved.get("run_id"))
                if (name not in selected or run is None or run["requirement"] != name
                        or run["fingerprint"] != selected[name]["fingerprint"]
                        or run["source_revision"] != selected[name]["source_revision"]
                        or saved.get("fingerprint") != run["fingerprint"]
                        or saved.get("source_revision") != run["source_revision"]):
                    raise StepFailed("provider retry differs from the active begun compile inputs")
            return prior
        # An open begun run whose producer stopped (a failed or cancelled
        # GitHub run, or a launch that never dispatched) is closed here with
        # its retained evidence, so only this leg relaunches; a running or
        # queued producer still refuses below, and a succeeded one is
        # collected and recorded, never interrupted (0.8.64: sm_89 run
        # 41364664603 left 124 open runs that had to be closed by hand).
        groups = []
        if callable(getattr(self, "close_stopped_compile_producers", None)):
            groups = self.close_stopped_compile_producers(leg, selected)
        succeeded = [g for g in groups if g["state"] == "succeeded"]
        if succeeded:
            attached = self.attach_succeeded_producer(leg, selected, succeeded[0], groups)
            if attached is not None:
                return attached
        runs = {}
        try:
            begun = ledger.begin_many(selected)
        except ValueError as error:
            held = "; ".join(f"{len(g['run_ids'])} run(s) {g['state']}: {g['reason']}"
                             for g in groups if not g.get("closed"))
            raise StepFailed("compile requirements refused a new build: " + str(error)
                             + (f" [producer: {held}]" if held else "")) from error
        for name, run_id in begun.items():
            wanted = selected[name]
            # Normal begin reuses an unchanged pass and refuses active work or
            # missing provenance. No free-text reason forces a repeat here.
            if run_id is not None:
                runs[name] = dict(run_id=run_id, source_revision=wanted["source_revision"],
                                  fingerprint=wanted["fingerprint"])
        if not runs:
            raise StepFailed("all compile inputs already have retained passes; restore/reconcile their artifacts "
                             "instead of launching another build")
        return dict(schema=compile_evidence.LAUNCH_SCHEMA, selected=sorted(selected), runs=runs)

    def leg_compile_names(self, leg):
        import release_compile_evidence as compile_evidence
        return {name for name, wanted in self.readiness().read()["requirements"].items()
                if compile_evidence.belongs_to_leg(wanted, leg.vendor, leg.arch)}

    def close_stopped_compile_producers(self, leg, names=None):
        """Classify a GitHub build leg's open begun compile runs by their
        producer (tools/release_stopped_producers.py) and interrupt, with the
        gh run JSON and failed-log excerpt (or the run listing) retained under
        compile-interruptions/, those whose producer concluded failure,
        cancelled, timed out or never dispatched. Returns the groups; the
        running, succeeded and unknown ones are left open for the caller."""
        if not ledger_on(self):
            return []
        import release_stopped_producers as producers
        if self.dry or getattr(self, "readonly", False) or type(leg) is not Leg or not producers.is_github_leg(leg):
            return []
        ledger = self.readiness()
        names = set(names) if names is not None else self.leg_compile_names(leg)
        groups = producers.Producers(lambda *a: self.gh(*a), release_github_build.WORKFLOW).classify(
            leg, ledger.read(), names, self.commit)
        producers.close_stopped(ledger, groups, self.rel / "compile-interruptions", leg.name)
        for group in groups:
            self.say(f"  {leg.name}: {len(group['run_ids'])} open compile run(s), producer {group['state']}: "
                     + group["reason"] + ("; interrupted (producer stopped, no qualification claim)"
                                          if group.get("closed") else ""))
        return groups

    def attach_succeeded_producer(self, leg, selected, group, groups):
        """A GitHub run that succeeded for this leg's open begun runs: record
        the leg from its own finished output, or relaunch its collector
        attached to that run (--run-id: download and verify, no compile), so
        the runs are recorded from the producer that made them, never
        interrupted. Returns the launch to reuse, or None after recording."""
        import release_compile_evidence as compile_evidence
        prov = read_json(leg.provenance_file) or {}
        prior = prov.get("compile_requirements") or {}
        document = self.readiness().read()
        runs = {row["id"]: row for row in document["runs"]}
        saved = prior.get("runs") or {}
        if (len(groups) != 1 or prior.get("schema") != compile_evidence.LAUNCH_SCHEMA
                or prior.get("selected") != sorted(selected)
                or group["run_ids"] != sorted(row.get("run_id") for row in saved.values())
                or any(name not in selected or runs[row["run_id"]]["requirement"] != name
                       or row.get("fingerprint") != selected[name]["fingerprint"]
                       or row.get("source_revision") != selected[name]["source_revision"]
                       for name, row in saved.items())):
            raise StepFailed(f"{leg.name}: {group['reason']} succeeded, but its open begun compile runs differ "
                             "from the leg's launch; reconcile before another build")
        source = prov.get("source_commit")
        if source and leg.done(source):
            self.record_compile_requirements(leg)
            return None
        if source != self.commit:
            raise StepFailed(f"{leg.name}: {group['reason']} built {str(source)[:12]}, not this freeze; "
                             "its output is not here to record")
        command = list(leg.command)
        if "--run-id" in command:
            del command[command.index("--run-id"):command.index("--run-id") + 2]
        leg.command = command + ["--run-id", str(group["github_run"])]
        self.say(f"  {leg.name}: collecting the succeeded GitHub run {group['github_run']} (no new compile)")
        return dict(prior, attached_github_run=group["github_run"])

    def record_compile_requirements(self, leg):
        """Parse the actual complete producer output for its original begun runs."""
        if not ledger_on(self):
            return None
        import release_compile_evidence as compile_evidence
        import release_requirement_receipts as receipts
        provenance = read_json(leg.provenance_file) or {}
        launch = provenance.get("compile_requirements", {})
        if launch.get("schema") != compile_evidence.LAUNCH_SCHEMA:
            self.say(f"  {leg.name}: compile readiness requires original launch provenance reconciliation; no rerun")
            return
        ledger = self.readiness()
        document = ledger.read()
        recorded = {attempt["run_id"] for attempt in document["attempts"]}
        runs = {run["id"]: run for run in document["runs"]}
        build = leg.release_build / "build"
        set_root = build / "sets" / leg.vendor / leg.arch
        admitted = []
        for name, begun in launch.get("runs", {}).items():
            run_id = begun["run_id"]
            if run_id in recorded:
                continue
            run = runs[run_id]
            output = self.rel / "compile-receipts" / run_id
            output.mkdir(parents=True, exist_ok=True)
            report_path = output / "compile-report.json"
            report = dict(schema=compile_evidence.REPORT_SCHEMA, producer=compile_evidence.TOOL,
                build_report=compile_evidence.reference(build / "build-provenance.json"),
                capture_report=compile_evidence.reference(build / "compile-inputs.json"),
                launch_report=compile_evidence.reference(leg.provenance_file),
                exit_report=compile_evidence.reference(leg.exit_file),
                set_manifest=compile_evidence.reference(set_root / "manifest.json"), set_root=str(set_root.resolve()))
            write_json(report_path, report)
            stamp = dict(schema=receipts.PROVENANCE_SCHEMA, requirement_id=name, kind="compile",
                         source_revision=run["source_revision"], input_fingerprint=run["fingerprint"],
                         report_sha256=sha256(report_path), run_id=run_id)
            write_json(output / "producer-inputs.json", stamp)
            try:
                receipt = compile_evidence.producer_payload(name,
                    dict(run["manifest"], inputs=run["inputs"]), report_path, stamp)
            except (ValueError, OSError, KeyError, TypeError) as error:
                raise StepFailed("retained release compilation needs provenance reconciliation; no rerun: "
                                 + str(error)) from error
            admitted.append(dict(run_id=run_id, status="passed", paths=[report_path, output / "producer-inputs.json"],
                summary="complete release build; retained source, compiler, flags and artifact bytes verified",
                exit_code=0, receipt=receipt, **receipts.coverage_summary(receipt)))
        ledger.record_many(admitted)

    def record_compile_failure(self, leg):
        """Retain an actual failed compiler producer; never infer from provisioning."""
        if not ledger_on(self):
            return None
        import release_compile_evidence as compile_evidence
        provenance = read_json(leg.provenance_file) or {}
        launch = provenance.get("compile_requirements", {})
        proof_path = leg.release_build / "build/build-provenance.json"
        capture_path = leg.release_build / "build/compile-inputs.json"
        proof, capture = read_json(proof_path) or {}, read_json(capture_path) or {}
        code, build_code = leg.exit_code(), proof.get("build_exit")
        if (launch.get("schema") != compile_evidence.LAUNCH_SCHEMA or not launch.get("runs")
                or proof.get("schema") != compile_evidence.BUILD_SCHEMA or proof.get("action") != "build"
                or type(code) is not int or not 0 < code < 124
                or type(build_code) is not int or not 0 < build_code < 124
                or capture.get("schema") != compile_evidence.CAPTURE_SCHEMA or capture.get("phase") != "before-build"):
            return  # No proof that a compiler/build-producer attempt completed with failure.
        if (proof.get("compile_inputs_sha256") != sha256(capture_path)
                or not proof.get("source_commit")
                or proof["source_commit"] != provenance.get("source_commit")
                or proof["source_commit"] != capture.get("source_commit")):
            raise StepFailed("failed compile evidence differs from its original launch; reconcile provenance")
        ledger = self.readiness()
        document = ledger.read()
        completed = {row["run_id"] for row in document["attempts"]}
        runs = {row["id"]: row for row in document["runs"]}
        identity = compile_evidence.digest([leg.name, sha256(leg.provenance_file), sha256(proof_path), code])
        retained = self.rel / "compile-failures" / identity
        retained.mkdir(parents=True, exist_ok=True)
        paths = []
        for path in (leg.log, leg.exit_file, leg.provenance_file, proof_path, capture_path):
            dest = retained / path.name
            if dest.exists() and sha256(dest) != sha256(path):
                raise StepFailed("retained compile failure bytes changed: " + str(dest))
            if not dest.exists():
                shutil.copy2(path, dest)
            paths.append(dest)
        failures = []
        for name, begun in launch["runs"].items():
            if begun["run_id"] in completed:
                continue
            run = runs.get(begun["run_id"])
            if (run is None or run["requirement"] != name or run["fingerprint"] != begun.get("fingerprint")
                    or run["source_revision"] != proof["source_commit"]):
                raise StepFailed("failed compile outcome does not identify its original begun inputs")
            failures.append(dict(run_id=run["id"], status="failed", paths=paths,
                summary=f"release build producer exited {build_code}; leg exited {code}; no compile coverage admitted",
                exit_code=code, expected=len(run["manifest"]["coverage"]), completed=0, failed=0, skipped=0))
        ledger.record_many(failures)

    # ------------------------------------------------------------ steps
    def frozen(self):
        return bool(self.state.get("commit")) and not getattr(self.args, "refreeze", False)

    #: vendor -> the read-only stock check of the box its gate rents (the same check the rental makes, alone)
    #: amd: DigitalOcean; "amd-hotaisle" is asked after it (stock_checks) when the run may rent from Hot Aisle
    STOCK_CHECKS = {"nvidia": ["bash", str(ROOT / "tools" / "nvidia_central.sh"), "stock"],
                    "amd": ["bash", str(ROOT / "tools" / "do_amd_steward.sh"), "stock"],
                    "amd-hotaisle": ["bash", str(ROOT / "tools" / "hotaisle_amd.sh"), "stock"]}

    def stock_checks(self, vendor):
        """The read-only stock checks of VENDOR's box, in the order its gate rents (amd: amd_box_providers())."""
        if vendor != "amd":
            return [self.STOCK_CHECKS[vendor]]
        keys = {"do": "amd", "hotaisle": "amd-hotaisle"}
        return [self.STOCK_CHECKS[keys[p]] for p in self.amd_box_providers() if keys[p] in self.STOCK_CHECKS]

    def step_box_stock(self):
        """BOX STOCK, THE FIRST STEP (lane release-family-1, 2026-11-28; OWED ONLY, lane release-advance-records-1,
        2026-12-01): every GPU a selected box step still OWES is looked up in the providers' read-only listings
        (tools/nvidia_central.sh stock, tools/do_amd_steward.sh stock). A vendor is not owed, and its stock is not
        asked, when this release holds its box, or when its gate job and its core verify columns already passed for
        this frozen source (box_step_owed). A vendor with no stock NO LONGER STOPS THE RELEASE (AGENTS.md part 4,
        Andrew 2026-12-01): it is written to the state as owed (`stock_owed`), the run does everything else, the
        vendor's gate step stops alone, and identity-admit stops with "owed: <vendor>". A rerun when stock exists
        runs only that vendor and goes on."""
        selected = self.selected_steps()
        vendors = sorted({v for step, v in BOX_CONSUMERS.items() if step in selected})
        if not vendors:
            return "not needed: no selected step rents a GPU"
        held = self.held_boxes()

        def passed(vendor):
            # a gate (and its core verify columns) that already passed for this freeze rents nothing (a resume);
            # anything unreadable is owed
            try:
                return self.box_step_owed("gate-" + vendor) is None
            except Exception:
                return False

        # (a box job kept in the advance store of wheel records was taken here until d644b934fd; the core verify's
        # columns are this frozen source's, so a vendor is owed unless its gate and its columns passed: box_step_owed)
        ask = [v for v in vendors if v not in held and (self.dry or not passed(v))]
        notes = []
        if not ask:
            with self._lock:
                self.state.pop("stock_owed", None)
            return "; ".join(["not needed: no selected gate owes a box"] + notes + ["%s held" % v for v in sorted(held)])
        if self.dry:
            return "would check stock: " + ", ".join(" then ".join(" ".join(c[1:]) for c in self.stock_checks(v))
                                                     for v in ask) \
                + ("" if not held else "; held: " + ", ".join(sorted(held))) + "".join("; " + n for n in notes)
        lines, missing = [], {}
        log = self.rel / "box-stock.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as fh:
            for v in ask:
                whys = []
                for check in self.stock_checks(v):   # amd: DigitalOcean, then Hot Aisle; the first with stock wins
                    try:
                        p = subprocess.run(check, capture_output=True, text=True, timeout=180)
                        out, rc = (p.stdout or "").strip(), p.returncode
                        fh.write("$ %s\n%s%s\n" % (" ".join(check), p.stdout or "", p.stderr or ""))
                    except (OSError, subprocess.SubprocessError) as exc:
                        out, rc = "%s: %s" % (type(exc).__name__, exc), 1
                    last = out.splitlines()[-1] if out else ""
                    if rc == 0 and last.startswith("STOCK "):
                        lines.append(last)
                        break
                    whys.append(last or "%s: stock check %s exited %s (see %s)" % (v, " ".join(check[1:2]), rc, log))
                else:
                    missing[v] = "; ".join(whys)
        with self._lock:
            if missing:
                self.state["stock_owed"] = {v: dict(why=why, at=now()) for v, why in missing.items()}
            else:
                self.state.pop("stock_owed", None)
            self.save()
        owed = ["OWED %s: no GPU in stock (%s): its gate stops alone, everything else runs, identity-admit stops with "
                "'owed: %s'; rerun when the provider has stock" % (v, why, v) for v, why in sorted(missing.items())]
        return "; ".join(lines + owed + notes + ["%s held" % v for v in sorted(held)])

    def step_freeze_version(self):
        files = ["bindings/mojolearn/_version.py", "bindings/pyproject.toml"]
        if self.frozen():
            text = file_at(self.commit, files[0]) or ""
            m = re.search(r'^__version__ = "([^"]*)"', text, re.M)
            if not m or m.group(1) != self.version:
                raise StepFailed(f"the frozen source {self.commit[:12]} says {m.group(1) if m else '?'}, not "
                                 f"{self.version}; --refreeze to freeze HEAD")
            return f"frozen source {self.commit[:12]} says {self.version}"
        current = re.search(r'^__version__ = "([^"]*)"', (ROOT / files[0]).read_text(), re.M).group(1)
        if current == self.version and f'version = "{self.version}"' in (ROOT / files[1]).read_text():
            return "already " + self.version
        if self.dry:
            return f"would set {current} -> {self.version} in {', '.join(files)}"
        return "set in " + ", ".join(set_version(ROOT, self.version))

    def step_freeze_changelog(self):
        if self.frozen():
            date = changelog_date(ROOT, self.version, text=file_at(self.commit, "CHANGELOG.md") or "")
            if not date:
                raise StepFailed(f"the frozen source {self.commit[:12]} has no `## {self.version} (published "
                                 "YYYY-MM-DD)` heading; --refreeze after writing it")
            return "published " + date + " (frozen source)"
        date = changelog_date(ROOT, self.version)
        if not date:
            raise StepFailed(f"CHANGELOG.md has no `## {self.version} (published YYYY-MM-DD)` heading. "
                             "Write the entry (publication date in UTC) and rerun.")
        return "published " + date

    def step_freeze_docs_facts(self):
        if self.frozen():
            return f"part of the frozen source {self.commit[:12]}"
        self.must(["pixi", "run", "write-docs-facts"], what="write-docs-facts")
        return "written"

    def step_freeze_commit(self):
        head = git("rev-parse", "HEAD")
        frozen = self.state.get("commit")
        refreeze = getattr(self.args, "refreeze", False)
        if frozen and not refreeze:
            # THE SOURCE NEVER MOVES BECAUSE MAIN MOVED (2026-09-25): a tooling
            # fix lands on main and this checkout runs it; the legs, columns and
            # receipts of the frozen source stay.
            return (f"source pinned at {frozen}" + (f"; tooling runs from HEAD {head[:12]}" if head != frozen else "")
                    + ("" if head == frozen else " (--refreeze moves the source to HEAD)"))
        if frozen and head != frozen and self.published_platforms():
            raise StepFailed(f"--refreeze refused: a wheel of {frozen[:12]} is already published; "
                             "a new source state needs a new version")
        allowed = set(release_files()) | set(docs_fact_files())
        # NOT through git(): it strips the output, and the first porcelain line
        # then loses its leading status blank, so ` M CITATION.cff` read as
        # `ITATION.cff` and the release's own citation sync was refused.
        porcelain = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                                   capture_output=True, text=True, check=True).stdout
        dirty = [line[3:] for line in porcelain.splitlines() if line.strip()]
        others = [p for p in dirty if p not in allowed]
        if others:
            raise StepFailed("tracked files changed outside the release bump; commit or revert them first: "
                             + " ".join(others[:10]))
        if dirty:
            self.must(["git", "-C", ROOT, "add", "--", *dirty], what="git add")
            self.must(["git", "-C", ROOT, "commit", "-q", "-m", f"Release {self.version}", "-m",
                       "Co-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>"],
                      what="git commit")
        branch = git("rev-parse", "--abbrev-ref", "HEAD")
        if branch == "HEAD":
            raise StepFailed("detached HEAD; release from a branch (main) so the commit can be pushed")
        # A rerun after main moved on (a fix landed while the legs built) must
        # not push the frozen commit over the newer main, and needs no push at
        # all when origin already contains it (0.8.16's second run stopped
        # here on a rejected non-fast-forward push).
        self.must(["git", "-C", ROOT, "fetch", "-q", "origin", branch], what="git fetch")
        contained = subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", "HEAD", f"origin/{branch}"]).returncode == 0
        if not contained:
            self.must(["git", "-C", ROOT, "push", "origin", f"HEAD:refs/heads/{branch}"], what="git push")
        if self.dry:
            return f"would freeze {'the bump commit' if dirty else head}"
        head = git("rev-parse", "HEAD")
        if self.state.get("commit") != head:
            # A new source commit (--refreeze). Nothing is discarded: every
            # later step checks its output, and a completed leg or column of the
            # earlier freeze is taken when what it built or tested is unchanged.
            earlier = [c for c in self.state.get("earlier_commits", []) + [self.state.get("commit")] if c]
            self.state = {"version": self.version, "commit": head, "earlier_commits": earlier,
                          "release_modes": list(self.release_modes),
                          "frozen_at": now(), "steps": {k: v for k, v in self.state["steps"].items()
                                                        if k.startswith("freeze-")}}
            self._plan = self._overlay = self._leg_env = self._tooling = None
            self.__dict__.pop("_admitted", None)
            self.save()
        return "frozen at " + head

    def step_identity_at_freeze(self):
        """IDENTITY ONCE, ON THE FROZEN SOURCE (Andrew 2026-11-05; the core verify's form, 2026-12-08): before
        anything is built or rented, the frozen source's core verify table (core/verify_table.mojo, compiled into
        every library of the release) must be what its recorded references and conformance cases give
        (tools/ops/gen_verify_table.py --check in the source checkout). A stale table stops the release here: run
        the generator, commit, --refreeze. Whether the references are this source's own CPU digests is the CPU
        column's question (identity-cpu). It runs no lane and rents nothing."""
        src = self.source_checkout(create=not self.dry)
        log = self.rel / "identity-at-freeze.log"
        rc = self.run([PY, str(Path(src) / "tools" / "ops" / "gen_verify_table.py"), "--check"], log=log, cwd=src)
        if self.dry:
            return None
        if rc != 0:
            raise StepFailed("the frozen source %s's core verify table is not what its references give "
                             "(tools/ops/gen_verify_table.py --check exited %s; log %s): run the generator, commit, "
                             "--refreeze" % (self.commit[:12], rc, log))
        refs = read_json(Path(src) / CORE_REFERENCE_FILES[0]) or {}
        rec = refs.get("recorded") or {}
        return ("core verify table current at the freeze: %d reference(s), recorded from %s at %s" % (
            len(refs.get("lanes") or {}), rec.get("column", "?"), str(rec.get("commit", "?"))[:12]),
                dict(identity_at_freeze=str(log)))

    def step_identity_cpu(self):
        """IDENTITY-CPU: THE CPU COLUMN of the core verify, first, on this machine (CoreVerifyColumns
        .core_local_column): the host library of the frozen source, every lane, and a record that must leave the
        frozen references as they are. Until d644b934fd it recorded the old package's cpu column on GitHub
        (cpu-identity-gate.yml) with the CPU wheel checks; the CPU native checks are native-checks' now."""
        return self.core_local_column("cpu", "identity-cpu")

    def refuse_device_lanes_after_publish(self, step):
        """NO IDENTITY LANE AFTER THE FIRST PUBLISH (Andrew 2026-11-05). Called by every DEVICE_LANE_STEPS step
        right before it would launch lanes on a device: once any platform of this release is published, it
        refuses (a read of an existing receipt is never refused; only a launch is)."""
        for publish in PUBLISH_STEPS:
            # defensive: partial Releases (tests' fakes) carry no state, and then nothing is published
            rec = ((getattr(self, "state", None) or {}).get("steps") or {}).get(publish)
            if rec and rec.get("done") and not str(rec.get("result", "")).startswith("none"):
                raise StepFailed(f"{step} would run identity lanes on a device after {publish} published "
                                 f"({rec.get('at')}: {str(rec.get('result', ''))[:120]}); identity runs once, before "
                                 "any publish (Andrew 2026-11-05). This platform ships in the next version")

    #: the rehearsal without --gpu-smoke: no python-tests (merged main ran them) and no GPU-box leg
    #: dry-runs (no GPU box builds); named with --only so an older source checkout's rehearsal parses it
    REHEARSAL_NO_GPU = ("wheel-audit-tests", "docs-facts", "ext-lists", "ext-lists-host", "platform-math")

    def step_rehearsal(self):
        work = self.rel / "rehearsal"
        only = [] if self.gpu_smoke() else ["--only", ",".join(self.REHEARSAL_NO_GPU)]
        self.must(["pixi", "run", "release-rehearsal", "--keep", work, *only], log=self.rel / "rehearsal.log",
                  what="release-rehearsal", cwd=self.src)
        return "PASS, logs " + str(work)

    # ------------------------------------------------------------ cross-compile (GitHub)
    XCC_WORKFLOW = "cross-compile-check.yml"
    # sm_90a out for 0.8.37 (gpu_plugins.py); sm_80 is the PTX slot, compiled like any arch
    # (Andrew 2026-10-10: PTX is a normal target; no flag).
    XCC_ARCHS = ",".join(arch for _, arch in release_reuse.ALL_LINUX_SETS)

    def gh(self, *args, log=None):
        """(exit code, stdout) of one `gh` call; stdout also to `log` when given."""
        p = subprocess.run(["gh", *[str(a) for a in args]], cwd=ROOT, capture_output=True, text=True)
        if log:
            Path(log).parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a") as fh:
                fh.write(p.stdout + p.stderr)
        return p.returncode, p.stdout

    def xcc_find_run(self, token, tries=24, workflow=None):
        """The run of `workflow` (default cross-compile-check) whose title carries `token` (the workflow's
        run-name), as (id, url); a dispatch takes a few seconds to appear."""
        workflow = workflow or self.XCC_WORKFLOW
        for _ in range(tries):
            rc, out = self.gh("run", "list", "--workflow", workflow, "--event", "workflow_dispatch",
                              "--limit", "30", "--json", "databaseId,displayTitle,url")
            for r in (json.loads(out or "[]") if rc == 0 else []):
                if token in r.get("displayTitle", ""):
                    return str(r["databaseId"]), r.get("url", "")
            self.sleep(5)
        raise StepFailed(f"the dispatched {workflow} run (token {token}) never appeared in gh run list")

    def step_cross_compile(self):
        """CROSS-COMPILE ON GITHUB, RELEASE ONLY, ON A RENTED BUILD BACKEND. The
        frozen commit's changed Linux GPU bindings, every tier and arch, each on
        its own free runner; diffed against the previous release's source commit
        (the reuse plan's base). Refuses when there is no such commit: it never
        widens. On the github backend it is NOT RUN (lane xcc-retire-1,
        2026-11-27): linux-builds compiles the same sources for the same targets
        and tiers on the same free runners, and competed with it for them; the
        legs now give what only it gave (each failed build named by binding,
        tier and arch with its first compiler errors, and STALLED after 240 s of
        flat compiler CPU and no output, bindings/linux/binding_timeout.sh).
        The receipt says NOT-RUN and why."""
        if self.args.build_backend not in RENTED_BUILD_BACKENDS:
            why = (f"not run (--build-backend {self.args.build_backend}: linux-builds compiles every changed binding x "
                   "tier x arch on the same free runners and names a failed or STALLED build itself)")
            if not self.dry:
                write_json(self.cross_compile_receipt(), dict(schema=self.XCC_SCHEMA, verdict="NOT-RUN",
                           commit=self.commit, backend=self.args.build_backend, reason=why, at=now()))
            return why
        prev = release_reuse.previous_release() or {}
        base = prev.get("source_commit")
        if not base:
            raise StepFailed("cross-compile: no published release record names a source commit to diff "
                             "against (bench/results/release_evidence/alpha-manifest-linux.json)")
        reused = self.cross_compile_reuse(base)
        if reused:
            return reused
        token = f"release-{self.version}-{self.commit[:12]}-{int(time.time())}"
        wf_ref = os.environ.get("MOJOLEARN_XCC_WORKFLOW_REF", "main")
        self.must(["gh", "workflow", "run", self.XCC_WORKFLOW, "--ref", wf_ref, "-f", f"ref={base}",
                   "-f", f"commit={self.commit}", "-f", f"archs={self.XCC_ARCHS}",
                   "-f", "tiers=" + ",".join(self.release_modes), "-f", f"token={token}",
                   # macos-build compiles the Darwin files on the same free runners (lane mac-speed-1)
                   "-f", "apple=false"],
                  what="gh workflow run " + self.XCC_WORKFLOW)
        if self.dry:
            return f"would dispatch {self.XCC_WORKFLOW} on {self.commit[:12]} vs {prev.get('version')} and wait"
        run_id, url = self.xcc_find_run(token)
        self.say(f"  cross-compile-check run {url} (waiting; log {self.rel / 'cross-compile.log'})")
        rc, _ = self.gh("run", "watch", run_id, "--exit-status", "--interval", "30",
                        log=self.rel / "cross-compile.log")
        if rc == 0:
            write_json(self.cross_compile_receipt(), dict(schema=self.XCC_SCHEMA, verdict="PASS", commit=self.commit,
                       base=base, archs=self.XCC_ARCHS, tiers=list(self.release_modes), run=url, at=now()))
            return f"PASS vs {prev.get('version')} ({base[:12]}): {url}", dict(run=url, base=base)
        _, out = self.gh("run", "view", run_id, "--json", "jobs", "--jq",
                         '.jobs[] | select(.conclusion != "success" and .conclusion != "skipped") | .name')
        names = [n for n in out.splitlines() if n.strip()]
        named = [n for n in names if n != "summary"] or names
        raise StepFailed(f"cross-compile-check on {self.commit[:12]} vs {prev.get('version')} ({base[:12]}) did "
                         f"not pass: {', '.join(named) or f'gh run watch exited {rc}'}; {url}")

    XCC_SCHEMA = "mojolearn.release-cross-compile.v1"
    #: Files outside the build scripts' source closures that still decide what
    #: cross-compile-check compiles and how: the toolchain pins, the workflow
    #: and its planner.
    XCC_INPUTS = ("pixi.toml", "pixi.lock", ".github/workflows/cross-compile-check.yml",
                  "tools/cross_compile_check.py", "tools/compile_watch.py")

    def cross_compile_receipt(self):
        return self.rel / "cross-compile.json"

    def kernel_changes(self, old, new):
        """Native build inputs that differ between two commits (None: unreadable).

        The build scripts' source closures (tools/release_reuse.tree_facts, the
        facts cross_compile_check.py selects its jobs from) and XCC_INPUTS.
        Empty means cross-compile-check at NEW compiles exactly what it compiled
        at OLD, from the same bytes."""
        import cross_compile_check as xcc
        cache = self.evidence / "release" / "identities"
        try:
            scripts = xcc.changed_scripts(release_reuse.facts_for_commit(old, cache),
                                          release_reuse.facts_for_commit(new, cache))
            names = git("diff", "--name-only", old, new, "--", *self.XCC_INPUTS).split()
        except (Exception, SystemExit):  # glue: an unreadable tree is never "unchanged"
            return None
        return sorted(["bindings/" + name for name in scripts] + names)

    def cross_compile_reuse(self, base):
        """A PASS of an earlier freeze of this version, against the same base, archs
        and tiers, when no native build input changed since that commit (plan item 2:
        0.8.63 reran it, about 30 minutes, on every freeze). Returns the step result or None."""
        for path in sorted(self.base.glob("*/cross-compile.json")):
            doc = read_json(path) or {}
            if (doc.get("schema") != self.XCC_SCHEMA or doc.get("verdict") != "PASS" or doc.get("base") != base
                    or doc.get("archs") != self.XCC_ARCHS or doc.get("tiers") != list(self.release_modes)
                    or not doc.get("commit")):
                continue
            passed = doc["commit"]
            changed = [] if passed == self.commit else self.kernel_changes(passed, self.commit)
            if changed is None or changed:
                self.say(f"  cross-compile: the PASS at {passed[:12]} is not reused: "
                         + ("its tree is unreadable" if changed is None else "changed " + ", ".join(changed[:5])))
                continue
            return (f"PASS reused from {passed[:12]} (no native build input changed since): {doc.get('run')}",
                    dict(run=doc.get("run"), base=base, reused_from=passed, receipt=str(path)))
        return None

    # ------------------------------------------------------------ reuse
    @property
    def plan_path(self):
        return self.rel / "reuse" / "plan.json"

    def plan(self):
        """The reuse plan of the frozen commit, as the builders run after the
        route overlay: read from the release directory when this commit's
        plan with this overlay is there, else computed (in memory only under
        --dry-run; never under --status)."""
        with self._lock:
            if self._plan is not None:
                return self._plan
            doc = read_json(self.plan_path)
            if (doc and doc.get("schema") == release_reuse.PLAN_SCHEMA and doc.get("commit") == self.commit
                    and release_reuse.record_modes(doc) == self.release_modes
                    and (doc.get("candidate_defines") or "") == candidate_defines(self)
                    and ",".join(doc.get("timed_sets") or []) == (candidate_timed(self) if self.candidate_base() else "")
                    and doc.get("linux_sets") == scoped_sets()
                    and bool((doc.get("previous") or {}).get("base")) == bool(self.candidate_base())
                    and not (doc.get("previous") or {}).get("pending")
                    and ("families" in doc) == self.family_plan_on()
                    and bool((doc.get("families") or {}).get("rebuild_all")) == self.rebuild_all()):
                if self.readonly:
                    self._plan = doc
                    return doc
                if (doc.get("builders_override") or {}) == self.builders_override():
                    self._plan = doc
                    return doc
            if self.readonly:
                return None
            override = self.builders_override()
            # evidence_root: a published candidate of this tree (a TestPyPI freeze under
            # <evidence>/release/<version>/<commit12>/) is weighed beside the PyPI record and
            # wins when it reuses more (release_reuse.candidate_builds, Andrew 2026-10-15)
            self._plan = release_reuse.make_plan(self.commit, self.evidence / "release" / "identities",
                                                 builders_override=override or None, evidence_root=self.evidence,
                                                 modes=self.release_modes, defines=candidate_defines(self),
                                                 base=self.candidate_base(), timed=candidate_timed(self),
                                                 rebuild_all=self.rebuild_all(), families=self.family_plan_on())
            if scoped_sets():
                self._plan["linux_sets"] = scoped_sets()   # a plan of other targets is not reused (above)
            return self._plan

    def candidate_base(self):
        """The base build a B arm reuses (tools/release_candidate.py, release_reuse.base_build), else None."""
        return getattr(self.args, "candidate_base", None) or None

    def family_plan_on(self):
        """Whether the reuse plan is made whole per family (tools/release_families.py, AGENTS.md part 4): a release,
        yes; a measurement build (tools/release.py candidate) or a B arm records no identity and keeps its
        per-binding rows."""
        return self.candidate_base() is None and not getattr(self.args, "candidate_version", "")

    def step_reuse_plan(self):
        plan = self.plan()
        m = self.overlay()
        if m["files"]:
            self.say(f"  route overlay from the tooling checkout ({self.tooling_commit[:12]}): "
                     + ", ".join(sorted(m["files"])))
        self.say(release_reuse.render(plan, full=self.dry))
        prev = plan.get("previous") or {}
        summary = "%d REUSE, %d BUILD, legs: %s" % (
            len(release_reuse.plan_rows(plan, decision="REUSE")), len(release_reuse.plan_rows(plan, decision="BUILD")),
            ", ".join(plan["legs"]) or "none")
        if self.dry:
            return "would write " + str(self.plan_path) + "; " + summary
        old = read_json(self.plan_path) or {}
        if (old.get("commit") != self.commit or old.get("builders_override") != plan.get("builders_override")
                or release_reuse.record_modes(old) != self.release_modes
                or old.get("candidate_defines") != plan.get("candidate_defines")
                or old.get("timed_sets") != plan.get("timed_sets")
                or old.get("linux_sets") != plan.get("linux_sets")
                or old.get("families") != plan.get("families")):
            write_json(self.plan_path, plan)
        return (f"against {prev.get('version', 'no published release')}"
                f"{' ' + (prev.get('channel') or 'pypi') if prev else ''}: {summary}; {self.plan_path}")

    def previous_wheel(self, platform):
        """The plan's source build's wheel for `platform` (the last PyPI
        release or a published candidate), verified against its record (a
        local copy, else the index it was published to)."""
        prev = (self.plan().get("previous") or {})
        if self.dry:
            info = prev.get(platform) or {}
            return Path("<published %s wheel %s>" % (platform, info.get("wheel", "?")))
        whl = release_reuse.published_wheel(prev, platform, self.evidence)
        # LEGACY_SPLIT_PACKAGES: a previous release up to 0.8.65 shipped its PTX set in
        # mojolearn-nvidia-ptx; its bytes stay reusable from that wheel.
        plugins = [k for k in PLUGIN_PACKAGES + LEGACY_SPLIT_PACKAGES if prev.get(k)] if platform == "linux" else []
        if plugins:
            # a split release: its Linux bytes are the core and its plugins
            wheels = [whl] + [release_reuse.published_wheel(prev, k, self.evidence) for k in plugins]
            return merge_split(wheels, self.rel / "reuse" / "previous-split" / whl.name)
        return whl

    # ------------------------------------------------------------ leg reuse by identity
    def admission_path(self, name):
        return self.rel / "legs" / f"{name}.reused.json"

    def admitted_leg(self, name):
        """The admission of a completed leg of an earlier freeze for NAME in this
        freeze, still true (its tree verifies), or None. Read-only."""
        doc = read_json(self.admission_path(name))
        if not doc or doc.get("admitted_for") != self.commit:
            return None
        cache = self.__dict__.setdefault("_admitted", {})
        key = (name, json.dumps(doc, sort_keys=True))
        if key in cache:
            return cache[key]
        vendor, arch = name.split("-", 1)
        ok, _, proof_sha = verify_leg_tree(doc["release_build"], vendor, arch, doc["built_from"], doc.get("exit_file"))
        cache[key] = doc if ok and proof_sha == doc.get("proof_sha256") else None
        return cache[key]

    def admitted_legs(self):
        out = {}
        for vendor, arch in release_reuse.LINUX_SETS:
            doc = self.admitted_leg(f"{vendor}-{arch}")
            if doc:
                out[f"{vendor}-{arch}"] = doc
        return out

    def leg_candidates(self, name, vendor, arch, ident):
        out = []
        here = self.rel.resolve()
        for p in sorted(self.base.glob(f"*/legs/{name}.provenance.json")):
            if p.parent.parent.resolve() == here:
                continue
            doc = read_json(p)
            if doc:
                out.append((str(p), doc))
        if ident:
            for e in self.ledger().find(f"build/{vendor}-{arch}/{ident['digest']}/"):
                if e.get("verdict") == "PASS" and e.get("provenance"):
                    out.append(("ledger " + e.get("key", "?"), e["provenance"]))
        return out

    def find_reusable_leg(self, name, vendor, arch, write=True):
        """(admission, why not): a completed leg of an earlier freeze whose set
        identity AND build tooling digest equal this freeze's, whose exit is 0,
        whose proof is complete for the commit it built, whose every binary is
        the proof's bytes and whose route overlay verified on the box. Anything
        else (unequal, unreadable, dirty tooling, missing evidence) is refused
        and the leg is built."""
        ident = self.set_identity(vendor, arch)
        if not ident:
            return None, "the set identity is unreadable (no plan, or a binding without a readable identity)"
        if not self.packer_takes_legs():
            return None, "the frozen source's packer predates leg origins in reuse.json"
        if (vendor, arch) == release_reuse.PTX_SET:
            packer = file_at(self.commit, "bindings/linux/pack_wheel.py") or ""
            if ("PTX_RELEASE_ADMISSION_SCHEMA" not in packer
                    or not file_at(self.commit, "bindings/linux/ptx_reuse.py")):
                return None, "the frozen packer cannot rebind retained PTX provenance; packaging support is missing"
        t = self.tooling()
        if not t["digest"]:
            return None, "the build tooling has uncommitted changes (" + ", ".join(t["dirty"]) + ")"
        why = []
        for where, c in self.leg_candidates(name, vendor, arch, ident):
            if c.get("source_commit") == self.commit:
                continue
            prior_ident = release_reuse.normalized_set_identity(c.get("set_identity"))
            neutral = None
            if prior_ident is not None and prior_ident["digest"] != ident["digest"]:
                neutral = self.byte_neutral_runtime_change(c["source_commit"], prior_ident, ident)
            if prior_ident is None or (prior_ident["digest"] != ident["digest"] and not neutral):
                why.append(f"{where}: set identity differs")
                continue
            if c.get("tooling_digest") != t["digest"]:
                why.append(f"{where}: build tooling differs")
                continue
            ok, reason, proof_sha = verify_leg_tree(c["release_build"], vendor, arch, c["source_commit"], c.get("exit_file"))
            if ok:
                ok, reason = overlay_verified(c, c.get("out_dir", ""))
            if not ok:
                why.append(f"{where}: {reason}")
                continue
            doc = dict(schema="mojolearn.release-leg-admission.v1", leg=name, set=f"{vendor}/{arch}",
                       built_from=c["source_commit"], built_with_tooling=c.get("tooling_commit"),
                       admitted_for=self.commit, admitted_with_tooling=t["commit"],
                       because=("the set identity (every binding identity of the set, the host bindings and the "
                                "runtime closure) and the build tooling digest equal this freeze's"
                                if not neutral else "every binding identity and the build tooling digest equal "
                                "this freeze's; the runtime closure differs only where no byte is built: " + neutral),
                       set_identity_digest=ident["digest"], tooling_digest=t["digest"],
                       original_set_identity=c.get("set_identity"),
                       release_build=c["release_build"], exit_file=c.get("exit_file"),
                       set_dir=str(Path(c["release_build"]) / "build" / "sets" / vendor / arch),
                       proof_sha256=proof_sha, provenance=where, at=now())
            if write and not self.dry and not self.readonly:
                write_json(self.admission_path(name), doc)
            return doc, None
        return None, "; ".join(why) or "no completed leg of an earlier freeze with this set identity"

    #: What the frozen source's PTX packer must carry before the PTX set can be
    #: taken with the host owner's bytes (bindings/linux/ptx_reuse.py binds the
    #: set's host files to the PTX leg's own original proof otherwise).
    PTX_HOST_OWNER_MARKER = "HOST_OWNER_ADMISSION"

    def requirement_units(self, vendor, arch):
        """(wanted requirements this leg owns, evaluated ledger rows, attempts
        by id), read without writing the ledger."""
        import release_compile_evidence as compile_evidence
        ledger = self.readiness()
        doc = ledger.read()
        rows = ledger.plan(self.readiness_manifest())
        wanted = {name: w for name, w in doc["requirements"].items()
                  if compile_evidence.belongs_to_leg(w, vendor, arch)}
        return wanted, rows, {a["id"]: a for a in doc.get("attempts", [])}

    def record_finished_legs(self, name, vendor, arch, ident):
        """Record, from its own output, each finished earlier-freeze leg whose begun
        compile runs were never recorded (0.8.63: cuda-sm_89 at 9e79e6e65085 needed
        record_compile_requirements by hand). A leg qualifies only when it exited 0,
        its proof is complete for the commit it built and its tree verifies; the
        receipt is parsed from that output exactly as linux-wait would have.
        Returns the provenance files recorded."""
        if self.dry or self.readonly:
            return []
        import release_compile_evidence as compile_evidence
        document = self.readiness().read()
        closed = ({a["run_id"] for a in document.get("attempts", [])}
                  | {i["run_id"] for i in document.get("interruptions", [])})
        begun = {r["id"] for r in document.get("runs", [])}
        recorded = []
        for where, c in self.leg_candidates(name, vendor, arch, ident):
            if where.startswith("ledger ") or not c.get("release_build") or not c.get("source_commit"):
                continue
            launch = c.get("compile_requirements") or {}
            open_runs = [r.get("run_id") for r in (launch.get("runs") or {}).values()
                         if r.get("run_id") in begun and r.get("run_id") not in closed]
            if launch.get("schema") != compile_evidence.LAUNCH_SCHEMA or not open_runs:
                continue
            workdir = Path(where).parent
            leg = Leg(name, vendor, arch, [], {}, c["release_build"], workdir, workdir / name)
            if leg.provenance_file.resolve() != Path(where).resolve() or not leg.done(c["source_commit"]):
                continue
            ok, reason, _ = verify_leg_tree(c["release_build"], vendor, arch, c["source_commit"], c.get("exit_file"))
            if not ok:
                self.say(f"  {name}: finished leg {where} is not recorded: {reason}")
                continue
            try:
                self.record_compile_requirements(leg)
            except StepFailed as error:
                self.say(f"  {name}: finished leg {where} is not recorded: {error}")
                continue
            self.say(f"  {name}: recorded the {len(open_runs)} begun compile run(s) of the finished leg {where}")
            recorded.append(where)
        return recorded

    #: bindings/portable_math files the build consumes: stage.py compiles
    #: portable_math.c (with powers_of_ten.h) into .libs. The rest of the
    #: directory (wheel.py's audit, tests, README) never reaches a compiled byte.
    PORTABLE_MATH_BUILD_INPUTS = ("bindings/portable_math/stage.py", "bindings/portable_math/portable_math.c",
                                  "bindings/portable_math/powers_of_ten.h")

    def byte_neutral_runtime_change(self, built_from, prior, ident):
        """Why a set identity change cannot alter the leg's compiled bytes, or None.

        Accepted only when every binding identity is equal, the runtime closure
        identities differ in nothing but the bindings/portable_math directory
        digest, and every file changed there since BUILT_FROM is not a build
        input (0.8.63: bindings/portable_math/wheel.py's audit logic). The
        earlier runtime identity is read from that freeze's own reuse plan and
        must hash to the runtime digest its leg recorded."""
        if prior.get("set") != ident.get("set") or prior.get("bindings") != ident.get("bindings"):
            return None
        old_plan = read_json(self.base / built_from[:12] / "reuse" / "plan.json") or {}
        old = (old_plan.get("runtime") or {}).get("identity")
        new = (self.plan().get("runtime") or {}).get("identity")
        if (old_plan.get("commit") != built_from or not isinstance(old, dict) or not isinstance(new, dict)
                or release_reuse.digest_of(old) != prior.get("runtime")
                or release_reuse.digest_of(new) != ident.get("runtime")):
            return None
        if {k: v for k, v in old.items() if k != "portable_math"} != {k: v for k, v in new.items() if k != "portable_math"}:
            return None
        try:
            changed = git("diff", "--name-only", built_from, self.commit, "--", "bindings/portable_math").split()
        except subprocess.CalledProcessError:
            return None
        if not changed or any(p in self.PORTABLE_MATH_BUILD_INPUTS for p in changed):
            return None
        return "only non-build files of bindings/portable_math changed (" + ", ".join(changed) + ")"

    def find_requirement_leg(self, name, vendor, arch, write=True):
        """(admission, why not, every owned unit retained) for a leg whose set
        identity changed ONLY in what it does not own.

        TAKE THE LEG WHOSE OWN UNITS PASSED (lane release-auto-reuse-2,
        2026-10-31; AGENTS.md "Reuse good old runs, automatically"). Every leg
        also stages the merged CPU host bindings and the runtime closure, so a
        host-only change (cluster/host/kmeans_oracle.mojo for 0.8.63) moved the
        set identity of cuda-sm_80 and hip-gfx942, and linux-builds then
        stopped: "all compile inputs already have retained passes". A leg is
        taken from an earlier freeze here when, and only when:
          * it is not the host owner (release_reuse.HOST_LEG), which builds;
          * every compile requirement it owns (release_compile_evidence
            .belongs_to_leg) reads `reuse` in the readiness ledger: the same
            declared inputs (binding identity, builders, flags, toolchain,
            image, compiler) with verified retained evidence;
          * that earlier leg was launched for exactly those units, and every
            unit it began is that unit's retained pass (the others it compiled
            under passes retained for the same inputs); the newest such leg wins;
          * its device bindings' identities equal this freeze's (only host
            rows and the runtime digest may differ);
          * its tree verifies (exit 0, a complete proof of the commit it
            built, every binary the proof's bytes) and its route overlay
            verified on the box.
        Its host bindings never ship: linux-assemble replaces them with the
        host owner's, built at this freeze, and refuses unless the runtime
        closure is byte-identical to the owner's. For the PTX set the frozen
        packer must support that (PTX_HOST_OWNER_MARKER). Anything else is
        refused with its reason."""
        if not ledger_on(self):
            return None, "not consulted: the requirements ledger is off (the core verify's admission decides)", False
        # The host owner may be taken too (its host bindings are then its own build of
        # these exact host inputs: it owns those units); see the owner check below.
        owner = (vendor, arch) == release_reuse.HOST_LEG
        ident = self.set_identity(vendor, arch)
        if not ident:
            return None, "the set identity is unreadable", False
        if not self.packer_takes_legs():
            return None, "the frozen source's packer predates leg origins in reuse.json", False
        if write:
            self.record_finished_legs(name, vendor, arch, ident)
        try:
            wanted, rows, attempts = self.requirement_units(vendor, arch)
        except (Exception, SystemExit) as exc:  # glue: an unreadable ledger is not "retained"
            if self.dry:
                return None, self.DRY_READINESS, False
            return None, f"the readiness ledger cannot be read ({exc})", False
        if not wanted:
            return None, "it owns no declared compile requirement", False
        open_units = sorted(n for n in wanted if rows.get(n, {}).get("action") != "reuse")
        if open_units:
            return None, (f"{len(open_units)} of its {len(wanted)} compile requirement(s) have no retained pass "
                          f"for the current inputs (e.g. {open_units[0]})"), False
        passed = {}
        for n in wanted:
            attempt = attempts.get(rows[n].get("attempt"))
            if not attempt or attempt.get("status") != "passed" or attempt.get("fingerprint") != wanted[n]["fingerprint"]:
                return None, f"{n}: the retained pass is not an attempt of the current inputs", True
            passed[n] = attempt["run_id"]
        if (vendor, arch) == release_reuse.PTX_SET and self.PTX_HOST_OWNER_MARKER not in (
                file_at(self.commit, "bindings/linux/ptx_reuse.py") or ""):
            return None, ("the frozen source's PTX packer (bindings/linux/ptx_reuse.py) binds the PTX set's host "
                          "bytes and set identity to the PTX leg's own proof, so the set cannot ship the host owner's "
                          "bytes; it needs packer support and a refreeze"), True
        device = {k: v for k, v in ident["bindings"].items() if "/host/" not in k}
        why = []
        # newest launch first: the latest complete build of these units wins
        for where, c in sorted(self.leg_candidates(name, vendor, arch, ident),
                               key=lambda wc: str(wc[1].get("launched_at") or ""), reverse=True):
            if c.get("source_commit") == self.commit:
                continue
            # THE LEG WAS LAUNCHED FOR EXACTLY THESE UNITS (`selected`), and every
            # unit it began (`runs`) is the retained pass of that unit. A unit it
            # did not begin already had a retained pass for the same inputs when
            # it launched (begin reuses an unchanged pass), and the leg compiled
            # it with the rest of its set: its bytes are under the leg's proof.
            launch = c.get("compile_requirements") or {}
            runs = launch.get("runs") or {}
            selected = launch.get("selected") or sorted(runs)
            if sorted(selected) != sorted(wanted) or not set(runs) <= set(wanted):
                why.append(f"{where}: it was launched for other compile units")
                continue
            if any(runs[n].get("run_id") != passed[n] or runs[n].get("fingerprint") != wanted[n]["fingerprint"]
                   for n in runs):
                why.append(f"{where}: a unit it began is not that unit's retained pass")
                continue
            prior = release_reuse.normalized_set_identity(c.get("set_identity"))
            if prior is None or {k: v for k, v in prior["bindings"].items() if "/host/" not in k} != device \
                    or prior.get("set") != ident.get("set"):
                why.append(f"{where}: a device binding identity differs")
                continue
            # The owner's host bindings ship in every set, so for it every binding
            # identity (host rows included) must equal this freeze's.
            if owner and prior["bindings"] != ident["bindings"]:
                why.append(f"{where}: a host binding identity of the host owner differs")
                continue
            ok, reason, proof_sha = verify_leg_tree(c["release_build"], vendor, arch, c["source_commit"],
                                                    c.get("exit_file"))
            if ok:
                ok, reason = overlay_verified(c, c.get("out_dir", ""))
            if not ok:
                why.append(f"{where}: {reason}")
                continue
            t = self.tooling()
            doc = dict(schema="mojolearn.release-leg-admission.v1", kind="compile-requirements", leg=name,
                       set=f"{vendor}/{arch}", built_from=c["source_commit"], built_with_tooling=c.get("tooling_commit"),
                       admitted_for=self.commit, admitted_with_tooling=t.get("commit"),
                       because=(f"every compile requirement it owns ({len(wanted)}) has a retained pass of its own "
                                "runs for the current inputs, its device binding identities equal this freeze's, "
                                + ("and, as the host owner, its host binding identities too; its host bindings ship"
                                   if owner else "and its host bindings are replaced by the host owner's")),
                       host_from=None if owner else host_owner_leg(), requirements={n: dict(run_id=passed[n],
                                                                         fingerprint=wanted[n]["fingerprint"])
                                                                 for n in sorted(wanted)},
                       set_identity_digest=ident["digest"], tooling_digest=c.get("tooling_digest"),
                       admitted_with_tooling_digest=t.get("digest"), original_set_identity=c.get("set_identity"),
                       release_build=c["release_build"], exit_file=c.get("exit_file"),
                       set_dir=str(Path(c["release_build"]) / "build" / "sets" / vendor / arch),
                       proof_sha256=proof_sha, provenance=where, at=now())
            if write and not self.dry and not self.readonly:
                write_json(self.admission_path(name), doc)
            return doc, None, True
        return None, "; ".join(why) or "no completed leg of an earlier freeze began these units", True

    def admit_published_ptx(self, write=True):
        """(admission, why not) of THE PUBLISHED PTX SET, taken whole when no
        PTX binding builds (release_reuse._settle_ptx, lane ptx-reuse
        2026-11-01). Its leg is the one that built the previous release's PTX
        bytes, read from the retained proof the plan found (the record's
        ptx-proof/, else that leg's tree under the evidence root; a record-only
        proof is materialized from the published wheel's own bytes). It is
        admitted only when that tree verifies (a complete proof of the commit it
        built, every device file the proof's bytes), the proof's device bytes are
        the published wheel's, its device identities are this freeze's and the
        frozen packer carries HOST_OWNER_ADMISSION: its host bindings are then
        the host owner's, built at this freeze, and ptx_reuse.rebind_manifest
        rebinds its original PTX_BASELINE.json to this commit inside assembly."""
        name = "%s-%s" % release_reuse.PTX_SET
        vendor, arch = release_reuse.PTX_SET
        plan = self.plan()
        proof = (plan or {}).get("ptx_proof")
        if not proof:
            return None, "the plan takes no published PTX set"
        if self.PTX_HOST_OWNER_MARKER not in (file_at(self.commit, "bindings/linux/ptx_reuse.py") or ""):
            return None, "the frozen source's PTX packer cannot ship the host owner's bytes in the PTX set"
        if not self.packer_takes_legs():
            return None, "the frozen source's packer predates leg origins in reuse.json"
        ident = self.set_identity(vendor, arch)
        if not ident:
            return None, "the set identity is unreadable"
        if self.dry:
            return None, "dry run: would take the published PTX set with the proof of " + proof["source"]
        whl = self.previous_wheel("linux")
        rb = release_reuse.materialize_ptx_leg(proof, whl, self.rel / "reuse" / "ptx-published" / "release-build")
        ok, reason, proof_sha = verify_leg_tree(rb, vendor, arch, proof["built_from"])
        if not ok or proof_sha != proof["proof_sha256"]:
            return None, f"the published PTX set's leg tree does not verify: {reason or 'its proof changed'}"
        shipped = release_reuse.linux_payload(whl).get("extensions") or {}
        named = read_json(Path(rb) / release_reuse.PTX_WITNESSES["proof"]).get("extensions") or {}
        if any(shipped.get(k) != v for k, v in named.items()):
            return None, "the proof's PTX bytes are not the published wheel's"
        doc = dict(schema="mojolearn.release-leg-admission.v1", kind="published-ptx", leg=name,
                   set=f"{vendor}/{arch}", built_from=proof["built_from"], admitted_for=self.commit,
                   admitted_with_tooling=self.tooling().get("commit"),
                   because=("no PTX binding builds: the published PTX set is taken whole with the original proof of "
                            "the leg that built it (" + proof["source"] + "); its device binding identities equal "
                            "this freeze's and its host bindings are replaced by the host owner's"),
                   host_from=host_owner_leg(), set_identity_digest=ident["digest"],
                   tooling_digest=proof.get("tooling_digest") or proof["proof_sha256"],
                   original_set_identity=proof["original_set_identity"], release_build=str(rb), exit_file=None,
                   set_dir=str(Path(rb) / "build" / "sets" / vendor / arch), proof_sha256=proof_sha,
                   provenance=proof["source"], at=now())
        if write and not self.readonly:
            write_json(self.admission_path(name), doc)
        return doc, None

    def host_owner_origin(self):
        """{name, dir, origin} of the host owner leg whose host/ ships in every
        set: the one built at THIS freeze, or the one taken whole from an
        earlier freeze (its set identity, host rows included, equals this
        freeze's, so its host bytes are a build of this freeze's host inputs).
        A host owner taken by compile requirements has no current host bytes
        and is refused (find_requirement_leg never takes it)."""
        owner = host_owner_leg()
        doc = self.admitted_leg(owner)
        if doc:
            if doc.get("kind") == "compile-requirements" and doc.get("host_from") is not None:
                raise StepFailed(f"the host owner {owner} was taken with another leg's host bytes")
            return dict(dir=Path(doc["set_dir"]), name=owner, origin=self.leg_origin(doc))
        leg = next((l for l in linux_legs(self) if l.name == owner), None)
        if leg is None:
            raise StepFailed(f"a leg is taken with the host owner's bindings and {owner} was neither built at "
                             "this freeze nor taken whole")
        vendor, arch = owner.split("-", 1)
        proof = leg.release_build / "build" / "build-provenance.json"
        ident = self.set_identity(vendor, arch) or {}
        return dict(dir=leg.release_build / "build" / "sets" / vendor / arch, name=owner,
                    origin=dict(source_commit=self.commit, leg=owner, proof_sha256=sha256(proof),
                                admitted_for=self.commit, set_identity_digest=ident.get("digest"),
                                tooling_digest=self.tooling().get("digest"), release_build=str(leg.release_build)))

    def packer_takes_legs(self):
        """The pack runs the SOURCE's pack_wheel.py; one older than leg
        origins would pack a taken leg's files as the published release's."""
        return "LEG_ORIGIN_KEYS" in (file_at(self.commit, "bindings/linux/pack_wheel.py") or "")

    def leg_origin(self, doc):
        """reuse.json's origin of an admitted leg (pack_wheel.LEG_ORIGIN_KEYS)."""
        return dict(source_commit=doc["built_from"], leg=doc["leg"], proof_sha256=doc["proof_sha256"],
                    admitted_for=doc["admitted_for"], set_identity_digest=doc["set_identity_digest"],
                    tooling_digest=doc["tooling_digest"], release_build=doc["release_build"],
                    **({"original_set_identity": doc["original_set_identity"]}
                       if doc.get("original_set_identity") else {}))

    def reused_leg_objects(self):
        out = []
        for name, doc in self.admitted_legs().items():
            vendor, arch = name.split("-", 1)
            out.append(Leg(name, vendor, arch, [], {}, doc["release_build"], self.rel / "legs", doc["release_build"]))
        return out

    def linux_group_plan(self):
        """Per Linux merged group, before any leg compiles: `hit (closure unchanged
        since <previous release>)` or `compile: <reason>` (tools/compile_closures.py
        group_plan: two `git archive` trees, closure-v2 rule, nothing built)."""
        previous = (self.plan().get("previous") or {}).get("source_commit")
        if not previous:
            return ["linux groups: no previous release commit; every group compiles"]
        try:
            sys.path.insert(0, str(ROOT / "tools"))
            import compile_closures
            return compile_closures.group_plan(self.src, previous, self.commit, "linux")
        except Exception as exc:  # a plan line is advice; never fail the step over it
            return [f"linux groups: no plan ({type(exc).__name__}: {exc})"]

    def step_readiness(self):
        """The frozen dependency analysis of this freeze, before the Linux legs and the macOS build need it
        (STEP_TABLE: "readiness"). release_requirement_dependencies.prefetch runs readiness_manifest in
        discovery rounds: every frozen snapshot a round asks for runs at once, on admission_jobs() workers
        (os.cpu_count() unless MOJOLEARN_ADMISSION_JOBS says otherwise; MOJOLEARN_ADMISSION_WORKER sends them
        to a held box), into the content-keyed snapshot cache; the last round is the real, sequential
        computation from that cache. Nothing is written to the ledger here: linux-builds, the gates and the
        publish read readiness_manifest themselves (the in-process cache, or the snapshot cache after a
        resume), so the ledger stays the one persistent RequirementsLedger of this version and
        --requirements-configuration is merged exactly as before. Skipped unless the ledger is on (ledger_on: a
        release without --identity-on-wheels)."""
        if not ledger_on(self):
            return Release.LEDGER_OFF
        import release_requirement_dependencies as dependencies
        jobs = dependencies.admission_jobs()
        worker = os.environ.get("MOJOLEARN_ADMISSION_WORKER") or "local"
        if self.dry:
            return (f"would run the frozen dependency analysis on {worker}, {jobs} snapshot worker(s) at once, "
                    "before linux-builds and macos-build")
        ran = []
        manifest = dependencies.prefetch(self.readiness_manifest, jobs=jobs, worker=worker,
                                         say=lambda line: self.say("  " + line), ran=ran)
        units = len(manifest.get("requirements", {}))
        failed = sum(1 for row in ran if not row.get("ok"))
        ledger = self.prefetch_ledger_rounds("readiness")
        return (f"{units} requirement unit(s); {len(ran)} frozen snapshot(s) run ({failed} failed), "
                f"{jobs} at once on {worker}; ledger: {ledger['summary']}",
                dict(snapshots=len(ran), snapshot_jobs=jobs, snapshot_worker=worker, ledger_prefetch=ledger))

    #: THE LEDGER'S ROUNDS, PREFETCHED BY THE STEP THAT MAKES THEM KNOWABLE (2026-11-07). Each step that reads the
    #: ledger (linux-builds: find_requirement_leg / begin_compile_requirements; gate-<vendor>: run_gate's
    #: readiness_status(write=True); the publish preflight and record: release_gate) asks for frozen snapshots
    #: whose requests depend on what exists then: the candidate wheel hashes (artifacts:<platform>) resolve the
    #: identity, candidate and runtime-<vendor> units, which decide the reference_closures bases and the retained
    #: producers' reconstructions; the identity admission commit (--identity-on-wheels,
    #: MOJOLEARN_IDENTITY_REFERENCE_AT) moves the revision the identity rows are judged at. So the producing step
    #: runs them, on every core, before it reports done: readiness for the freeze (linux-builds' rounds),
    #: linux-pack for the NVIDIA/AMD candidate wheels and macos-build for the Apple one (before gate-boxes
    #: rents: 0.8.66 run e, both gates ran the analysis serially on the Mac for 20+ min with the NVIDIA pod and
    #: the AMD droplet held), identity-admit for its admission commit (the publish preflight's rounds).
    # identity-admit is not here (post-ledger-once, Andrew 2026-11-07): no step after it consults the ledger
    # (publication_gate); they read its written record.
    LEDGER_PREFETCH_AFTER = ("linux-pack", "macos-build")

    def prefetch_ledger_rounds(self, after):
        """Every frozen snapshot the ledger's read-only evaluation asks for now (readiness_status(write=False):
        the manifest, the retained producers' reconstructions, the reference closures, the equivalence
        proofs), run at once through release_requirement_dependencies.prefetch into the snapshot cache, so the
        writing read of a later step finds them cached. Read-only: nothing is written to the ledger. A failure
        is reported, never fatal: the later step evaluates (and fails) exactly as it would have."""
        import release_requirement_dependencies as dependencies
        ran, started = [], time.monotonic()
        try:
            dependencies.prefetch(lambda: self.readiness_status(write=False), ran=ran,
                                  say=lambda line: self.say("  " + line))
            error = None
        except Exception as problem:  # noqa: BLE001 - the step that needs the ledger reports it
            error = f"{type(problem).__name__}: {str(problem)[:300]}"
        doc = dict(after=after, snapshots=len(ran), failed=sum(1 for row in ran if not row.get("ok")),
                   seconds=round(time.monotonic() - started, 1), error=error)
        doc["summary"] = (f"{doc['snapshots']} ledger snapshot(s) prefetched after {after} in {doc['seconds']} s"
                          + (f" ({doc['failed']} failed)" if doc["failed"] else "")
                          + (f"; the evaluation stopped: {error}" if error else ""))
        self.say("  " + doc["summary"])
        return doc

    def have_readiness(self, rec):
        # Done at this freeze by this tooling: the snapshot cache it filled is keyed by revision, request and
        # analyzer, so a resumed linux-builds reads it without running a worker. Another tooling commit (a
        # changed analyzer) runs the step again.
        return rec.get("result") if rec.get("tooling_commit") == self.tooling_commit else None

    def step_linux_builds(self):
        if candidate_pack(self) == "here" and not self.dry and read_json(self.plan_path) != self.plan():
            # the pack runner packs the Mac's plan, never one of its own (its evidence root holds only the records
            # the Mac sent): a plan it would make differently is refused, not packed
            raise StepFailed(f"the pack runner's reuse plan differs from the Mac's {self.plan_path}; pack this "
                             "build with --pack local")
        legs = linux_legs(self)
        for line in self.linux_group_plan():
            self.say("  " + line)
        prev = (self.plan().get("previous") or {}).get("version")
        if not legs:
            return f"no build leg: every Linux binding is taken from {prev} (nothing rented for builds)"
        launch, taken, refused = [], [], []
        for leg in legs:
            if leg.running():
                self.say(f"  {leg.name}: already running (pid {leg.pid()}), log {leg.log}")
                continue
            if leg.done(self.commit):
                self.say(f"  {leg.name}: already done at this freeze")
                continue
            doc = self.admitted_leg(leg.name)
            why = None
            if not doc:
                doc, why = self.find_reusable_leg(leg.name, leg.vendor, leg.arch)
            if not doc:
                # Not the same set: its own compile units may still all have
                # retained passes (find_requirement_leg). Then it is taken, or
                # refused by name: launching it would only stop at begin.
                doc, why_units, retained = self.find_requirement_leg(leg.name, leg.vendor, leg.arch)
                if not doc and retained:
                    refused.append(f"{leg.name}: every compile requirement it owns has a retained pass, and no "
                                   f"earlier leg can be taken for it: {why_units} (set identity: {why})")
                    self.say("  " + refused[-1])
                    continue
                why = f"{why}; by compile requirements: {why_units}" if why_units else why
            if doc:
                taken.append(leg.name)
                self.say(f"  {leg.name}: TAKEN, not launched: built from {doc['built_from'][:12]} "
                         f"({doc['provenance']}), admitted for {doc['admitted_for'][:12]} because {doc['because']}")
                continue
            self.say(f"  {leg.name}: {leg.describe()}  [{self.plan()['leg_reasons'].get(leg.name, '')}]"
                     + (f"  (not reusable: {why})" if why else ""))
            launch.append(leg)
        ptx_name = "%s-%s" % release_reuse.PTX_SET
        if ptx_name not in {l.name for l in legs} and (self.plan() or {}).get("ptx_proof") \
                and not self.admitted_leg(ptx_name):
            # NO PTX BINDING BUILDS: the published PTX set is taken whole
            doc, why = self.admit_published_ptx()
            if doc:
                taken.append(ptx_name)
                self.say(f"  {ptx_name}: TAKEN, not launched: the published set built from {doc['built_from'][:12]}, "
                         f"proved by {doc['provenance']}")
            elif self.dry:
                self.say(f"  {ptx_name}: {why}")
            else:
                refused.append(f"{ptx_name}: the plan takes the published PTX set and it cannot be admitted: {why}")
                self.say("  " + refused[-1])
        if self.dry:
            return (f"would launch {len(launch)} leg(s) ({self.args.build_backend})"
                    + (f"; would take {', '.join(taken)} from an earlier freeze" if taken else "")
                    + (f"; REFUSED {'; '.join(refused)}" if refused else ""))
        if launch and candidate_pack(self) == "here":
            # the pack runner launches nothing: every leg's tree was downloaded before this ran
            # (tools/release_remote_pack.py fetch_legs); a leg not done here is a missing or refused tree
            raise StepFailed("the pack runner found leg(s) not done: " + ", ".join(l.name for l in launch)
                             + " (their trees did not download or do not verify; see the fetch lines above)")
        launch_detached(self, launch)
        if refused:
            # The other legs are launched; nothing is rebuilt for the refused one.
            raise StepFailed("; ".join(refused))
        return (f"{len(launch)} leg(s) launched or running ({self.args.build_backend})"
                + (f"; taken from an earlier freeze: {', '.join(taken)}" if taken else ""))

    # ------------------------------------------------------------ macOS
    def macos_wheel(self):
        found = sorted((self.rel / "macos").glob("mojolearn-*-macosx_*.whl"))
        return found[-1] if found else None

    def stale_preflight(self, phase):
        """THE STALE-ARTIFACT PRE-FLIGHT (tools/release_stale_artifacts.py): every untracked or ignored file in the
        source checkout's bindings/mojolearn/ that the wheel's package-data globs would ship and this build does not
        produce is moved (never deleted) to <commit12>/stale-artifacts/<timestamp>/, each path logged, before
        PHASE runs (0.8.65: three stray extensions each cost a 75-minute build before build_release_wheel.sh
        refused them). A dry run lists them and moves nothing."""
        import release_stale_artifacts as stale
        merged = os.environ.get("MOJOLEARN_MERGED_BINDINGS", "1") != "0"
        moved, receipt = stale.preflight(self.src, self.rel / "stale-artifacts", self.release_modes, byte_lm=True,
                                         merged=merged, phase=phase, dry=self.dry, log=lambda m: self.say("  " + m))
        if receipt:
            with self._lock:
                self.state.setdefault("stale_artifacts", []).append(dict(phase=phase, receipt=str(receipt),
                                                                         moved=len(moved), at=now()))
                self.save()
        return moved, receipt

    def macos_backend(self):
        return getattr(self.args, "macos_build_backend", None) or "github"

    def macos_gha_out(self):
        """tools/apple_github_build.py run's directory for this freeze (the wheel, the pack's cache and log, the
        smoke receipts, the group records)."""
        return self.rel / "macos-gha"

    def step_macos_build(self):
        w = self.macos_wheel()
        if w and wheel_commit(w) == self.commit:
            return "have " + w.name
        self.stale_preflight("build")
        if self.macos_backend() == "github":
            return self.macos_build_github()
        # Four builds at once, as measured on the 10-core M4, never more than
        # this Mac's slot ceiling (tools/mac_slot.py slot_count), which
        # mac_slot.py would otherwise refuse.
        sys.path.insert(0, str(ROOT / "tools"))
        import mac_slot
        slots = str(min(4, mac_slot.slot_count()))
        # The binary cache is the build's provenance (key = exact source closure,
        # flags, toolchain -> compiled bytes): keep it release-scoped so the
        # compile-apple rows are admitted from it (macos-release-build) and a
        # shared cache's pruning can never remove it.
        import bincache
        env = dict(MOJOLEARN_BINCACHE_DIR=str(self.macos_bincache()), **bincache.MACOS_RELEASE_COMPILE_ENV,
                   MOJOLEARN_BUILD_JOBS=slots, MOJOLEARN_RELEASE_MODES=" ".join(self.release_modes))
        # CROSS-RELEASE HITS (2026-11-04). The cache stays release-scoped, but
        # an archive whose closure-v2 key an earlier release already built is
        # copied in from that release's cache (verified, tools/bincache.py
        # seed_archive) instead of compiled: a group compiles only when its
        # import closure, flags or toolchain changed since some earlier release.
        # THE ONE MAC CACHE IS THE FIRST SEED (2026-11-07): the development
        # build of the frozen commit (tools/development_build.py, --layout
        # release on macOS) compiled these same groups there with these keys,
        # when it ran in this source checkout (repo_path is a key field).
        seeds = self.macos_bincache_seeds()
        if seeds:
            env["MOJOLEARN_BINCACHE_SEED_DIRS"] = os.pathsep.join(str(d) for d in seeds)
        # ONE FIXED TREE FOR THE LAPTOP BUILD (lane mac-speed-1, 2026-11-27): the key carries the checkout path
        # (bincache repo_path: the rpath into .pixi is baked in), and a per-freeze checkout at
        # <version>/source/<commit12>/ made every group of 0.9.0's f6a2ad489a build miss (the 12 groups whose
        # closures were unchanged differed in repo_path alone, macos-bincache/provenance/keys). It is also this
        # pipeline's own tree, so the linux pack never reads a checkout the macOS build is writing in.
        src = self.macos_build_tree()
        for line in self.macos_cache_plan(env, src):
            self.say("  " + line)
        plan = self.plan()
        reuse = release_reuse.plan_rows(plan, release_reuse.MACOS, "REUSE")
        # A MERGED macOS BUILD (MOJOLEARN_MERGED_BINDINGS, default 1) compiles
        # each merged file whole: per-binding reuse cannot place one member's
        # published bytes, and build_release_wheel.sh refuses a reuse plan in
        # that layout, so every macOS binding is built.
        merged = os.environ.get("MOJOLEARN_MERGED_BINDINGS", "1") != "0"
        env["MOJOLEARN_MERGED_BINDINGS"] = "0" if not merged else "1"
        if merged and reuse:
            self.say(f"  merged macOS bindings: {len(reuse)} reusable per-binding file(s) are built instead "
                     "(MOJOLEARN_MERGED_BINDINGS=0 reuses them in the per-binding layout)")
            reuse = []
        if reuse:
            store = self.rel / "reuse" / "macos"
            if self.dry:
                self.say(f"  {len(reuse)} macOS binding(s) would be placed from the published "
                         f"{plan['previous']['version']} wheel, verified against its RECORD")
            else:
                release_reuse.assemble_macos(plan, self.previous_wheel("macos"), store, say=self.say)
            env.update(MOJOLEARN_REUSE_PLAN=str(store / "macos-plan.json"), MOJOLEARN_REUSE_DIR=str(store))
        # without --gpu-smoke: --build-only (the checklist's preverified build; macos-smoke's self-test gates it)
        self.must([PY, str(ROOT / "tools" / "mac_slot.py"), "--slots", slots, "run", "--",
                   "./bindings/macos/build_release_wheel.sh", *([] if self.gpu_smoke() else ["--build-only"])],
                  env=env, log=self.rel / "macos-build.log", what="build_release_wheel.sh", cwd=src)
        if self.dry:
            return "would copy bindings/dist/*.whl to " + str(self.rel / "macos")
        # WRITE BACK: what this build compiled joins the one Mac cache, so the
        # next development build or release of an unchanged group places it.
        copied = bincache.copy_archives(self.macos_bincache(), self.mac_cache())
        self.say(f"  one Mac cache {self.mac_cache()}: {copied['copied']} archive(s) copied, "
                 f"{copied['present']} present, {len(copied['conflicts'])} conflict(s), "
                 f"{len(copied['rejected'])} rejected")
        built = sorted((src / "bindings" / "dist").glob(f"mojolearn-{self.version}-*-macosx_*.whl"))
        if len(built) != 1 or wheel_commit(built[0]) != self.commit:
            raise StepFailed(f"expected one macOS wheel of {self.commit} in {src}/bindings/dist, found {built}")
        (self.rel / "macos").mkdir(parents=True, exist_ok=True)
        dest = self.rel / "macos" / built[0].name
        shutil.copy2(built[0], dest)
        return f"{dest.name} sha256 {sha256(dest)}"

    def macos_build_tree(self):
        """THE LAPTOP macOS BUILD'S FIXED TREE: <release root>/macos-build-tree, one detached worktree of ROOT that
        every freeze of every version checks its commit out into (git checkout --detach --force, then git clean of
        everything untracked except .pixi), so the bincache keys (repo_path) of an unchanged group are equal from
        one freeze and one release to the next. Held under an fcntl lock for the step (one macOS build at a time).
        Verified a clean, complete checkout of the commit before use (_source_problem)."""
        c = self.commit
        p = self.base.parent / "macos-build-tree"
        if self.dry or self.readonly:
            return p
        import fcntl
        lock = open(p.parent / ".macos-build-tree.lock", "a+")
        fcntl.flock(lock, fcntl.LOCK_EX)
        self.__dict__.setdefault("_held_locks", []).append(lock)   # released when this process exits
        if not (p / ".git").exists():
            self._add_source(p, c)
        else:
            for cmd in (["checkout", "--detach", "--force", c], ["sparse-checkout", "disable"],
                        ["clean", "-ffdx", "-e", ".pixi", "-q"]):
                rc = subprocess.run(["git", "-C", str(p), *cmd], capture_output=True, text=True)
                if rc.returncode != 0:
                    raise StepFailed(f"the macOS build tree {p}: git {' '.join(cmd[:2])} failed: {rc.stderr.strip()[-300:]}")
            self._verify_source(p, c)
        self.say(f"  macOS build tree: {p} at {c[:12]} (one path for every freeze: the cache keys carry it)")
        return p

    def macos_build_github(self):
        """macos-build on GitHub's free standard macOS runners (tools/apple_github_build.py run): one job per merged
        file at once, the pack and its gates, the smoke there; the wheel, the pack's log and cache come home as the
        laptop build's would (macos/<wheel>, macos-build.log, macos-bincache/), so every later step and the ledger
        adapter read them unchanged."""
        out = self.macos_gha_out()
        cmd = [PY, str(ROOT / "tools" / "apple_github_build.py"), "run", "--commit", self.commit, "--out", str(out),
               "--modes", " ".join(self.release_modes)]
        ref = getattr(self.args, "candidate_ref", "") or os.environ.get("MOJOLEARN_APPLE_WORKFLOW_REF", "")
        if ref:
            cmd += ["--ref", ref]
        self.must(cmd, log=self.rel / "macos-gha.log", what="apple_github_build.py run")
        if self.dry:
            return "would build the macOS wheel on GitHub (macos-15) and copy it to " + str(self.rel / "macos")
        built = sorted((out / "apple-wheel" / "wheel").glob(f"mojolearn-*-macosx_*.whl"))
        if len(built) != 1 or wheel_commit(built[0]) != self.commit:
            raise StepFailed(f"expected one macOS wheel of {self.commit} from GitHub in {out}, found {built}")
        shutil.copy2(out / "apple-wheel" / "macos-build.log", self.rel / "macos-build.log")
        cache = self.macos_bincache()
        if cache.exists():
            shutil.rmtree(cache)
        shutil.copytree(out / "apple-wheel" / "macos-bincache", cache)
        (self.rel / "macos").mkdir(parents=True, exist_ok=True)
        dest = self.rel / "macos" / built[0].name
        shutil.copy2(built[0], dest)
        return f"{dest.name} sha256 {sha256(dest)} (GitHub macos-15)"

    def macos_runner_lanes(self):
        """The runner's Apple-lanes record for this wheel ({} when absent or for other bytes)."""
        w = self.macos_wheel()
        p = self.macos_gha_out() / "apple-smoke" / "apple-lanes" / "apple-lanes.json"
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            return {}
        return d if w and d.get("wheel_sha256") == sha256(w) else {}

    def smoke_python(self):
        for name in ("python3.12", "python3.13", "python3.11", "python3.14", "python3.10"):
            if shutil.which(name):
                return shutil.which(name)
        raise StepFailed("no python3.10..3.14 on PATH for the macOS smoke venv")

    def macos_self_test(self):
        """Without --gpu-smoke, the receipt publish-macos needs: tools/wheel_self_test.py."""
        return self.rel / "self-test-macos" / "results.json"

    def macos_self_test_passed(self):
        """The old macOS wheel self-test (tools/wheel_self_test.py, `verify --tamper-test` of the old package) is gone
        (2026-12-08): no receipt of it passes. The Apple column is the core verify in gate-apple."""
        return False

    def step_macos_smoke(self):
        """Runs nothing since 2026-12-08: the Apple column is the core verify in gate-apple (its tamper test included,
        tools/ops/core_verify_column.sh). Until d644b934fd this was the old package's wheel self-test
        (tools/wheel_self_test.py, `verify --tamper-test`) or, with --gpu-smoke, qualify_verifier_wheel.py."""
        return "SKIPPED: the Apple column is the core verify in gate-apple"

    # ------------------------------------------------------------ Linux
    def step_linux_wait(self):
        legs = [l for l in linux_legs(self) if not self.admitted_leg(l.name)]
        taken = self.reused_leg_objects()
        if not legs:
            if taken:
                return "no leg to wait for: " + ", ".join(l.name for l in taken) + " taken from an earlier freeze"
            return "no leg to wait for (every Linux binding is reused)"
        if self.dry:
            return "would wait for " + ", ".join(l.name for l in legs)
        if candidate_pack(self) == "here" and any(l.exit_code() != 0 for l in legs):
            raise StepFailed("the pack runner found leg(s) that did not finish on the Mac: "
                             + ", ".join(f"{l.name} (exit {l.exit_code()})" for l in legs if l.exit_code() != 0))
        if not any(l.pid() or l.exit_code() is not None for l in legs):
            launch_detached(self, legs)
        tried = {l.name: 0 for l in legs}
        pending = {l.name: 0 for l in legs}
        told = set()
        # A leg that failed on stock walks to its next GPU type AT ONCE, while
        # the other legs keep running (0.8.19: the sm_89 leg sat an hour behind
        # the AMD build before its walk).
        while True:
            again = []
            for l in legs:
                if l.running() or l.exit_code() is None:
                    continue
                if (l.exit_code() == release_github_build.DOWNLOAD_PENDING_EXIT and type(l) in (Leg, RemoteLeg)
                        and pending[l.name] < DOWNLOAD_PENDING_RELAUNCHES):
                    # its run succeeded and only the artifact download failed: collect that run again
                    # (launch_detached attaches by --run-id), never a failed leg
                    pending[l.name] += 1
                    self.say(f"  {l.name}: its run succeeded, the download did not; collecting it again "
                             f"({pending[l.name]}/{DOWNLOAD_PENDING_RELAUNCHES})")
                    again.append(l)
                    continue
                walk = NVIDIA_WALK.get(l.arch) if l.vendor == "cuda" and "--gpu" in l.command else None
                if walk and l.exit_code() != 0 and no_stock(l.log, l.workdir / l.name, l.out_dir) and tried[l.name] + 1 < len(walk):
                    tried[l.name] += 1
                    i = l.command.index("--gpu")
                    self.say(f"  {l.name}: {l.command[i + 1]} has no stock; trying {walk[tried[l.name]]}")
                    l.command[i + 1] = walk[tried[l.name]]
                    l.compile_provider_retry = True
                    again.append(l)
            if again:
                launch_detached(self, again)
                continue
            for l in legs:
                # RED BUILDS REPORT EARLY (lane fx-build-tools, 2026-11-18): a leg that failed (no walk or relaunch
                # above took it) is named with its first compiler error at once, while the others still run;
                # before, the first error was read only after the slowest leg ended (40-122 min after the shard)
                if l.name not in told and not l.running() and l.exit_code() not in (None, 0):
                    told.add(l.name)
                    import release_candidate
                    err = release_candidate.legs_first_error([l.workdir / l.name, l.out_dir])
                    # BY BINDING, TIER AND ARCH (lane xcc-retire-1): the leg's BUILD FAILED lines
                    named = release_github_build.leg_build_failures(l.name, l.workdir / l.name, l.out_dir)
                    self.say(f"  {l.name}: FAILED (exit {l.exit_code()}, log {l.log})"
                             + ("; " + "; ".join(named) if named else f"; first error: {err}" if err else "")
                             + ("; waiting for " + ", ".join(x.name for x in legs if x.running())
                                if any(x.running() for x in legs) else ""))
            if not any(l.running() for l in legs):
                break
            self.say("  waiting: " + ", ".join(f"{l.name}={'running' if l.running() else l.exit_code()}"
                                                for l in legs))
            self.sleep(60)
        bad = []
        for l in legs:
            if l.exit_code() != 0 or not l.proof_ok(self.commit):
                self.record_compile_failure(l)
                closed = []
                if callable(getattr(self, "close_stopped_compile_producers", None)):
                    # A stopped producer's open runs close now, so the next
                    # linux-builds relaunches only this leg without a hand step.
                    try:
                        closed = [g for g in self.close_stopped_compile_producers(l) if g.get("closed")]
                    except (StepFailed, ValueError, OSError) as error:
                        self.say(f"  {l.name}: open compile runs not closed: {error}")
                named = release_github_build.leg_build_failures(l.name, l.workdir / l.name, l.out_dir)
                bad.append(f"{l.name} (exit {l.exit_code()}, log {l.log}"
                           + ("".join("; " + row for row in named[:LEG_FAILURES_IN_STOP])
                              + (f"; {len(named) - LEG_FAILURES_IN_STOP} more in its GHA/build-failures.json"
                                 if len(named) > LEG_FAILURES_IN_STOP else ""))
                           + (f"; {sum(len(g['run_ids']) for g in closed)} open compile run(s) interrupted, "
                              f"producer {closed[0]['state']}; linux-builds relaunches it" if closed else "") + ")")
                continue
            ok, why = overlay_verified(read_json(l.provenance_file), l.out_dir)
            if not ok:
                bad.append(f"{l.name} ({why})")
            else:
                # Preserve independent completed compile units even if another
                # leg fails; cross-leg packaging checks below remain separate.
                self.record_compile_requirements(l)
        if bad:
            raise StepFailed("build leg(s) failed: " + ", ".join(bad)
                             + ". Inspect retained evidence; repair or reconcile before another build.")
        if candidate_pack(self) == "github":
            # THE TREES STAY ON GITHUB (lane fx-pack-offload): the host-byte comparison, the host composition and
            # the leg records read the trees, so they run in this same step on the pack runner
            # (candidate-pack.yml runs linux-wait again there, on the downloaded trees, before it assembles)
            return ("all legs built on GitHub: " + ", ".join(l.name for l in legs)
                    + "; their trees stay there and the pack job checks, assembles and packs them")
        # A leg taken by its compile requirements, or the published PTX set
        # taken whole, ships the host owner's host bindings (linux-assemble
        # replaces its own), so its stale host bytes are not compared here.
        shipped = [l for l in taken if (self.admitted_leg(l.name) or {}).get("kind")
                   not in ("compile-requirements", "published-ptx")]
        owner_taken = any(l.name == host_owner_leg() for l in shipped)
        # A host owner taken whole ships its host/ in every set (linux-assemble,
        # release_reuse.assemble_linux host_owner); the built legs' own host
        # bytes are then never packed, so they are not compared.
        mismatch = {} if owner_taken else host_digest_mismatches(legs + shipped)
        composition = None
        if mismatch:
            lines = [f"{name}: " + ", ".join(f"{leg}={d[:12]}" for leg, d in row.items())
                     for name, row in sorted(mismatch.items())]
            if shipped:
                raise StepFailed("host bindings differ across legs and a leg is taken from an earlier freeze "
                                 "(a host composition needs every leg's original build):\n  " + "\n  ".join(lines[:12]))
            self.say("  host bindings differ across legs:\n    " + "\n    ".join(lines[:12]))
            composition = compose_host_mismatch(legs, mismatch, self.src, self.rel / HOST_COMPOSITION_DIR)
            for name, row in composition["taken"].items():
                self.say(f"  {name}: taken from {row['from_leg']} ({row['sha256'][:12]}; cache key "
                         f"{(row.get('cache_key') or '?')[:16]}, compiled from {(row.get('compiled_from_commit') or '?')[:12]}; "
                         + ", ".join(f"{leg} {o.get('outcome')}" for leg, o in (row.get("origins") or {}).items())
                         + ") for every set: " + composition["why"])
            self.say(f"  host composition receipt {composition['receipt']} sha256 {composition['receipt_sha256']}")
        with self._lock:
            if composition:
                self.state["host_composition"] = composition
            else:
                self.state.pop("host_composition", None)
            self.save()
        for l in legs:
            self.record_leg(l)
        if composition:
            return ("all legs built; host bindings composed from " + composition["owner"] + " ("
                    + ", ".join(composition["taken"]) + " differed; receipt " + composition["receipt"] + ")")
        return ("all legs built; host bindings byte-identical across " + ", ".join(l.name for l in legs + taken)
                + (f" ({', '.join(l.name for l in taken)} taken from an earlier freeze)" if taken else ""))

    def host_composition(self):
        """linux-wait's retained host composition record, or None. Its receipt
        must still be the bytes linux-wait recorded."""
        rec = self.state.get("host_composition")
        if not rec:
            return None
        receipt = Path(rec["receipt"])
        if not receipt.is_file() or sha256(receipt) != rec.get("receipt_sha256"):
            raise StepFailed(f"the host composition receipt {receipt} is missing or changed; --redo linux-wait")
        return rec

    def record_leg(self, leg):
        """A leg that built, in the PASS ledger, keyed by what it built."""
        prov = read_json(leg.provenance_file) or {}
        ident = prov.get("set_identity") or {}
        if not ident.get("digest") or not prov.get("tooling_digest"):
            return
        ok, _, proof_sha = verify_leg_tree(leg.release_build, leg.vendor, leg.arch, self.commit, leg.exit_file)
        if not ok:
            return
        self.ledger_put(release_ledger.build_key(leg.vendor, leg.arch, ident["digest"], prov["tooling_digest"]), dict(
            verdict="PASS", kind="build", set=f"{leg.vendor}/{leg.arch}", source_commit=self.commit,
            tooling_commit=prov.get("tooling_commit"), provenance=prov,
            evidence=dict(release_build=str(leg.release_build), proof_sha256=proof_sha, log=str(leg.log))))
        self.record_compile_requirements(leg)

    def linux_final(self):
        """The final Linux core wheel (mojolearn_core-*, beside its plugins)."""
        return self.split_final("linux")

    def split_final(self, package):
        """A final split wheel: package 'linux' (mojolearn-core), a plugin
        ('nvidia', 'amd') or 'linux-meta' (the Linux mojolearn)."""
        prefix = SPLIT_PACKAGES[package][1]
        # A corrected unpublished artifact gets a new immutable path. Original
        # candidate receipts must still resolve the exact bytes they admitted;
        # overwriting linux/final would destroy their historical provenance.
        retained = (getattr(self, "state", {}).get("final_wheel_overrides") or {}).get(package)
        if retained:
            path = Path(retained["path"])
            if (not path.is_file() or not path.name.startswith(f"{prefix}-{self.version}-")
                    or not path.name.endswith(".whl") or "-manylinux" not in path.name
                    or sha256(path) != retained.get("sha256")):
                raise StepFailed(f"corrected {package} artifact is missing, changed, or misidentified")
            return path
        found = sorted((self.rel / "linux" / "final").glob(f"{prefix}-*-manylinux*.whl"))
        return found[-1] if found else None

    def split_packages(self):
        """The split packages the Linux sets pack: every one for a release; for a measurement build scoped by
        --targets (release_reuse.scope_linux_sets) the core, the vendor wheels of its sets, and the meta wheel only
        when every vendor is in (pack_wheel.split_kinds packs exactly these from the sets it is given)."""
        wheels = release_reuse.scoped_wheels()
        meta = set(release_reuse.SET_WHEELS.values()) <= set(wheels)
        return [k for k in SPLIT_PACKAGES if k == "linux" or k in wheels or (k == "linux-meta" and meta)]

    def split_finals(self):
        return {k: self.split_final(k) for k in self.split_packages()}

    def assembled_marker(self):
        return self.rel / "reuse" / "sets" / "assembled.json"

    def needs_published_linux(self):
        plan = self.plan()
        built = {l.name for l in linux_legs(self)} if not self.dry else set(plan["legs"])
        taken = set(self.admitted_legs())
        return (bool(release_reuse.plan_rows(plan, release_reuse.LINUX, "REUSE"))
                or plan["runtime"]["decision"] == "REUSE"
                or any(f"{v}-{a}" not in built | taken for v, a in release_reuse.LINUX_SETS))

    def assembly_needed(self):
        """True when the plan takes any Linux bytes from the published wheel or
        a leg of an earlier freeze is taken; otherwise the packer reads the
        legs' sets directly, as before."""
        plan = self.plan()
        return (bool(release_reuse.plan_rows(plan, release_reuse.LINUX, "REUSE"))
                or plan["runtime"]["decision"] == "REUSE" or bool(self.admitted_legs()))

    def assembled_ok(self):
        d = read_json(self.assembled_marker())
        if not d:
            return False
        return (d.get("commit") == self.commit and d.get("plan_sha256") == sha256(self.plan_path)
                and sorted(d.get("taken") or []) == sorted(self.admitted_legs()))

    def step_linux_assemble(self):
        if candidate_pack(self) == "github":
            # on the pack runner, beside the trees (candidate-pack.yml); linux-pack starts that job
            return "on GitHub: the pack job (.github/workflows/candidate-pack.yml) assembles beside the trees"
        # the assembled sets of this plan first: a done assembly is never refused again (0.8.65)
        if self.assembly_needed() and self.assembled_ok():
            return "have " + str(self.assembled_marker().parent)
        composition = self.host_composition()
        if not self.assembly_needed():
            if composition:
                return ("not needed: every Linux binding is built by the legs; the host set of every leg is "
                        + composition["owner"] + "'s, composed in " + composition["sets"])
            return "not needed: every Linux binding is built by the legs"
        taken = self.admitted_legs()
        built = [l for l in linux_legs(self) if l.name not in taken]
        legs = {l.name: l.release_build / "build" / "sets" / l.vendor / l.arch for l in built}
        leg_reuse = {n: dict(dir=Path(d["set_dir"]), origin=self.leg_origin(d)) for n, d in taken.items()}
        host_owner = None
        for n, d in taken.items():
            if (d.get("kind") == "compile-requirements" or (d.get("kind") == "published-ptx" and d.get("host_from"))) \
                    and not self.dry:
                leg_reuse[n]["host_from"] = self.host_owner_origin()
        owner_doc = taken.get(host_owner_leg())
        if owner_doc and owner_doc.get("kind") != "compile-requirements" and built and not self.dry:
            # The host owner is taken whole; the legs built here ship its host/.
            host_owner = self.host_owner_origin()
        if composition:
            # A RETAINED HOST COMPOSITION IN A REUSE ASSEMBLY (0.8.65): linux-wait
            # found the legs' host bytes differ (build-machine-dependent host
            # codegen) and selected the owner leg's. The assembly ships that
            # owner's host/ in every set it assembles, through the same path as
            # a host owner taken whole, and reuse.json names every host file with
            # its source leg; the packer validates the assembled sets through
            # reuse.json. The composition receipt stays the witness of why and
            # is named in the assembled marker; linux-pack does not pass it
            # again, because release_host_composition.validate_assembly binds
            # each set to its original manifest and proof, which a reuse
            # assembly replaces.
            if composition["owner"] != host_owner_leg():
                raise StepFailed("the host bindings are composed from " + composition["owner"]
                                 + ", not the host owner leg " + host_owner_leg())
            if host_owner is None and not self.dry:
                host_owner = self.host_owner_origin()
            self.say("  the retained host composition's owner " + composition["owner"]
                     + " ships its host bindings in every assembled set (receipt " + composition["receipt"] + ")")
        plan = self.plan()
        if self.dry:
            n = len(release_reuse.plan_rows(plan, release_reuse.LINUX, "REUSE"))
            return (f"would take {n} binding(s) and the runtime closure from the published "
                    f"{(plan['previous'] or {}).get('version')} Linux wheel into {self.rel / 'reuse' / 'sets'}"
                    + (f", over the sets of {', '.join(legs)}" if legs else " (no leg ran)")
                    + (f", and the sets of {', '.join(taken)} from an earlier freeze" if taken else "")
                    + (f", with the host bindings of {composition['owner']} (retained host composition)"
                       if composition else ""))
        whl = self.previous_wheel("linux") if self.needs_published_linux() else None
        for name, d in legs.items():
            if not d.is_dir():
                raise StepFailed(f"{name} has no set directory at {d}; run linux-wait")
        dest = self.rel / "reuse" / "sets"
        # DISK (2026-11-16: seven of eight arms died here with ENOSPC, 5.6 GB free): the measured bytes the assembly
        # and the pack still write per Linux set (release_candidate.ASSEMBLE_PER_LINUX_SET_BYTES), times the sets
        # about to assemble, must be free first; otherwise refuse with the numbers instead of crashing half-written
        import release_candidate
        refusal = release_candidate.space_refusal(
            self.rel, len(release_reuse.LINUX_SETS) * release_candidate.ASSEMBLE_PER_LINUX_SET_BYTES,
            f"linux-assemble of {len(release_reuse.LINUX_SETS)} Linux set(s)")
        if refusal:
            raise StepFailed(refusal)
        try:
            release_reuse.assemble_linux(plan, whl, legs, dest, say=self.say, leg_reuse=leg_reuse,
                                         host_owner=host_owner)
        except SystemExit as exc:
            raise StepFailed(str(exc))
        write_json(self.assembled_marker(), dict(
            commit=self.commit, plan_sha256=sha256(self.plan_path), wheel=str(whl) if whl else None,
            wheel_sha256=sha256(whl) if whl else None, legs=sorted(legs), taken=sorted(taken),
            taken_from={n: d["built_from"] for n, d in taken.items()}, at=now(),
            host_composition=(dict(owner=composition["owner"], receipt=composition["receipt"],
                                   receipt_sha256=composition["receipt_sha256"]) if composition else None)))
        return (f"{dest}: sets assembled" + (f" from {whl.name}" if whl else "")
                + (f" and legs {', '.join(sorted(legs))}" if legs else "")
                + (f"; taken from an earlier freeze: {', '.join(sorted(taken))}" if taken else "")
                + (f"; host bindings of {composition['owner']} in every set (retained host composition)"
                   if composition else ""))

    def pack_inputs(self):
        """(set directories, proofs, manifests) for pack_wheel.py and audit.sh:
        the assembled sets when the release reuses anything, else the legs'.
        A leg taken from an earlier freeze gives no proof (its set is named in
        reuse.json with its origin)."""
        taken = self.admitted_legs()
        legs = [l for l in linux_legs(self) if l.name not in taken]
        proofs = [leg.release_build / "build" / "build-provenance.json" for leg in legs]
        # A leg taken by its compile requirements gives no proof either: every
        # file of its set is named in reuse.json (its device bytes by the earlier
        # leg, its host/ by the host owner) and the PTX set's rebound manifest is
        # proved by ptx_reuse.validate_admission inside the packer.
        if self.assembly_needed():
            base = self.rel / "reuse" / "sets"
            sets = sorted({base / vendor for vendor, _ in release_reuse.LINUX_SETS})
            manifests = [base / vendor / arch / "manifest.json" for vendor, arch in release_reuse.LINUX_SETS]
            return sets, proofs, manifests
        composition = self.host_composition()
        if composition:
            # every leg's set with the owner leg's host bytes; the proofs stay the originals
            base = Path(composition["sets"])
            sets = sorted({base / leg.vendor for leg in legs})
            manifests = [base / leg.vendor / leg.arch / "manifest.json" for leg in legs]
            return sets, proofs, manifests
        sets = [leg.release_build / "build" / "sets" / leg.vendor for leg in legs]
        manifests = [leg.release_build / "build" / "sets" / leg.vendor / leg.arch / "manifest.json" for leg in legs]
        return sets, proofs, manifests

    def step_linux_pack(self):
        """--profile release-split: the core and both plugins from the same
        sets and proofs, each through audit.sh (the core first: a plugin's
        audit names the core's runtime from the core beside it) and the
        directory-entry strip, then split_audit over the final set."""
        finals = self.split_finals()
        if all(finals.values()) and wheel_commit(finals["linux"]) == self.commit:
            # a final set whose runtime bytes differ from its own LINUX_PAYLOAD (the GitHub-packed 7f5eac7eab base,
            # 2026-11-19) is not this step's output: every B arm on it is refused, so it packs again
            drift = [f"{w.name}: {line}" for w in finals.values() for line in release_reuse.payload_runtime_mismatches(w)]
            if not drift:
                return "have " + ", ".join(w.name for w in finals.values())
            self.say("  the final wheels' runtime bytes differ from their LINUX_PAYLOAD; packing again: " + "; ".join(drift))
        if candidate_pack(self) == "github":
            # THE PACK ON GITHUB (lane fx-pack-offload, 2026-11-19; Andrew: offload the laptop): this same step,
            # with linux-wait's tree checks and linux-assemble, runs on a free runner beside the trees
            # (.github/workflows/candidate-pack.yml); the Mac uploads the build's records and downloads linux/final
            import release_remote_pack
            return release_remote_pack.pack_on_github(self)
        if self.assembly_needed() and not self.dry and not self.assembled_ok():
            raise StepFailed("the assembled sets are not there or not this plan's; run linux-assemble")
        sets, proofs, manifests = self.pack_inputs()
        if not self.dry:
            # audit.sh runs every wheel through Docker; a down daemon fails the pack after the sets were assembled
            # (2026-11-14: Docker Desktop was closed, "Cannot connect to the Docker daemon", exit 125, one resume).
            # Refuse here, before the pack dir is moved aside, so the resume is a restart of this one step.
            d = subprocess.run(["docker", "info"], capture_output=True, text=True)
            if d.returncode != 0:
                raise StepFailed("docker is not running (audit.sh needs it): " + (d.stderr or d.stdout).strip()[:200]
                                 + "; start Docker Desktop (open -a Docker) and rerun this step")
        src = self.src
        if not self.dry:
            # THE GENERATED SOURCES IN THE PACK'S SOURCE ROOT (0.9.0, pack run 46090383312): the legs' inventories
            # list the gitignored generated tables (core/archive_unicode_names_generated.mojo at its own path and
            # under build/generated-sources/<run>/), and the packer checks their bytes against the source root's
            # copy (tools/generated_source_check.py). A fresh checkout of the commit holds none (the laptop macOS
            # build made one there until it moved to its own fixed tree; the pack runner never had one):
            # FileNotFoundError. The tracked generator writes them here, each verified against its tracked pin
            # before it is kept (tools/generated_sources.py prepare); the evidence stays in the release directory.
            self.must([PY, str(ROOT / "tools" / "generated_sources.py"), "prepare", "--repo", str(src),
                       "--evidence", str(self.rel / "linux-pack-generated-sources")],
                      log=self.rel / "linux-pack-generated-sources.log", what="generated_sources.py prepare")
        dist = self.rel / "linux"
        if dist.exists() and not self.dry:
            dist.rename(dist.with_name("linux.failed-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")))
        args = ["pixi", "run", "-e", "pkg", "pack-linux-wheel", "--profile", "release-split"]
        for s_ in sets:
            args += ["--set", s_]
        for p_ in proofs:
            args += ["--build-proof", p_]
        composition = None if self.dry else self.host_composition()
        pack_cwd = src
        if composition and self.assembly_needed():
            # the assembled sets already carry the owner's host bindings, named in
            # each set's reuse.json (linux-assemble); the receipt is not re-validated
            self.say("  the assembled sets carry the host bindings of " + composition["owner"]
                     + " (retained host composition; receipt " + composition["receipt"] + ")")
            composition = None
        if composition:
            # The receipt is validated by this tooling's release_host_composition.py
            # (the frozen source's copy may predate the receipt it reads), so the
            # tooling checkout packs, reading the shipped source from the frozen one.
            args += ["--host-composition", composition["receipt"], "--source-root", src]
            pack_cwd = ROOT
            self.say("  packing with the retained host composition " + composition["receipt"]
                     + " (host bindings from " + composition["owner"] + ")")
        # (--require-adapters went with the framework adapters, 2026-11-30, docs/TOMBSTONES.md mojolearn_train)
        if getattr(self.args, "candidate_version", ""):
            # a measurement build (tools/release.py candidate): the local version and the defines, never the release's
            args += ["--local-version", self.args.candidate_version]
            if candidate_defines(self):
                args += ["--candidate-defines", candidate_defines(self)]
            if "--source-root" not in args:
                # the tooling's packer (it has --local-version; the candidate's source may predate it) reading the
                # shipped source from the candidate's checkout: the retained-host-composition route above, unchanged
                args += ["--source-root", src]
                pack_cwd = ROOT
        # THE LEGS' libMojolearnMath.so, on every packing host: without --portable-math-helper the packer's
        # portable_math/wheel.py (the SOURCE's copy) rebuilds it with the packing host's `cc` on Linux and keeps the
        # set's file on the Mac. 2026-11-19: the ubuntu-24.04 pack runner (GCC 13.3) shipped 9b82408bae1d where the
        # legs (GCC 11.4) built 35c849364120, the bytes LINUX_PAYLOAD records, and release_reuse refused every arm.
        # (each set's arch directories carry one, built by the same leg image; given only when they all agree)
        helpers = sorted(h for s_ in sets for h in Path(s_).glob("*/.libs/libMojolearnMath.so") if h.is_file())
        if helpers and not self.dry and len({sha256(h) for h in helpers}) == 1:
            args += ["--portable-math-helper", str(helpers[0])]
        elif helpers and not self.dry:
            self.say("  the sets' libMojolearnMath.so differ; the packer's own rule applies (the payload check below "
                     "refuses a mismatch): " + ", ".join(f"{h} {sha256(h)[:12]}" for h in helpers))
        args += ["--out", dist]
        # the vendor wheel's README says which native set ships unsmoked (no Hopper box held)
        unsmoked = sorted(self.smoke_notes("nvidia"))
        # ONE MAC SLOT, NOT THE "mac" TOKEN (2026-11-07): the pack is Python (zip, audits, strip) and compiles
        # nothing, so it shares the Mac through tools/mac_slot.py like any CPU job: the macOS build holds
        # min(4, slot_count()) slots (4 of the 10-core M4's 5), and the 5th admits the pack while the build
        # runs, under mac_slot's load and free-memory test. Before, the scheduler's exclusive "mac" token
        # held it behind macos-build, macos-smoke and gate-apple.
        if candidate_pack(self) != "here":
            # the pack runner (candidate-pack.yml) is a whole free runner for this one job: no Mac slot there
            args = [PY, str(ROOT / "tools" / "mac_slot.py"), "run", "--"] + args
        self.must(args, env=dict(MOJOLEARN_RELEASE_UNSMOKED_ARCHES=",".join(unsmoked)) if unsmoked else None,
                  log=self.rel / "linux-pack.log", what="pack_wheel.py", cwd=pack_cwd)
        final_dir = dist / "final"
        if not self.dry:
            final_dir.mkdir(parents=True, exist_ok=True)

        def audit_and_strip(package):
            project, prefix = SPLIT_PACKAGES[package]
            packed = sorted(dist.glob(f"{prefix}-*.whl")) if not self.dry else [dist / f"<packed {prefix}>.whl"]
            if len(packed) != 1:
                raise StepFailed(f"expected one packed {project} wheel in {dist}, found {packed}")
            self.must(["bash", "bindings/linux/audit.sh", packed[0], *manifests],
                      log=self.rel / f"linux-audit-{package}.log", what=f"audit.sh {project}", cwd=src)
            repaired = sorted((dist / "audit" / "repaired").glob(f"{prefix}-*-manylinux*.whl")) if not self.dry \
                else [dist / "audit" / "repaired" / f"<repaired {prefix}>.whl"]
            if len(repaired) != 1:
                raise StepFailed(f"expected one repaired {project} wheel, found {repaired}")
            self.must([PY, str(ROOT / "tools" / "strip_wheel_dir_entries.py"), repaired[0],
                       final_dir / repaired[0].name, "--receipt", final_dir / f"dir-entry-strip-{package}.json"],
                      what=f"strip_wheel_dir_entries.py {project}")

        # THE CORE FIRST, THEN EVERY OTHER WHEEL AT ONCE (lane fx-pack-offload, 2026-11-19): a plugin's audit reads
        # only the core wheel beside it (its runtime names and its tag) and writes its own show-/repair-/twine-
        # <dist>.txt and repaired wheel, and each strip writes its own final wheel and receipt, so the plugins and
        # the meta wheel are independent units once the core's audit is done. Before, they ran one after another.
        # On the Mac they still do: its Docker Desktop VM died under this step's serial load on 2026-11-19 (502 from
        # the socket, audit.sh exit 125), and the Mac's pack is now the fallback (`release.py candidate --pack
        # local`, the release); the runner (Docker native, 4 vCPU, audit.sh --cpus 2 each) runs them at once.
        packages = self.split_packages()
        if packages[0] != "linux":
            raise StepFailed(f"the core packs first; the split packages are {packages}")
        audit_and_strip(packages[0])
        rest = packages[1:]
        if self.dry or len(rest) < 2 or sys.platform == "darwin":
            for package in rest:
                audit_and_strip(package)
        else:
            import concurrent.futures as cf
            tag, step = getattr(self._tl, "tag", ""), getattr(self._tl, "step", None)

            def in_step(package):
                # the step's log prefix and ledger context are thread-local (run_step sets them on its own thread)
                self._tl.tag, self._tl.step = tag, step
                return audit_and_strip(package)

            with cf.ThreadPoolExecutor(max_workers=min(len(rest), os.cpu_count() or 1)) as pool:
                for done in [pool.submit(in_step, package) for package in rest]:
                    done.result()
        if self.dry:
            return ("would pack " + ", ".join(SPLIT_PACKAGES[k][0] for k in self.split_packages())
                    + " from the sets " + ",".join(f"{v}/{a}" for v, a in release_reuse.LINUX_SETS)
                    + ", audit and strip each")
        finals = self.split_finals()
        sys.path.insert(0, str(ROOT / "tools"))
        from wheel_api_audit import split_audit
        # a measurement build's local-version wheels may be over their PyPI limit (pack_wheel --local-version,
        # 2026-11-28): split-audit.json lists them under over_limit and candidate.json records them; a release
        # passes no candidate_version and refuses an over-limit wheel here exactly as before
        measurement = bool(getattr(self.args, "candidate_version", ""))
        report = split_audit([w for w in finals.values() if w], allow_over_limit=measurement)
        write_json(final_dir / "split-audit.json", report)
        if report["problems"] or not all(finals.values()):
            raise StepFailed("the final split wheels fail their audit: " + "; ".join(report["problems"] or ["missing"]))
        for row in report.get("over_limit") or []:
            self.say(f"  WARNING {row['wheel']}: {row['compressed_bytes'] / 2**20:.1f} MiB, over the PyPI limit of "
                     f"{row['pypi_limit_bytes'] / 2**20:.0f} MiB; allowed for a measurement build; a release refuses "
                     "it until bindings/pypi_limits.json records a grant")
        # every final wheel's runtime bytes are the ones its own LINUX_PAYLOAD records: the bytes a B arm reuses
        # from this base (release_reuse.extract_member refuses any other). 2026-11-19: a GitHub-packed base whose
        # packer rebuilt libMojolearnMath.so passed this step and failed all 12 arms on it.
        drift = [f"{w.name}: {line}" for w in finals.values() for line in release_reuse.payload_runtime_mismatches(w)]
        if drift:
            raise StepFailed("the final wheels' runtime bytes differ from their LINUX_PAYLOAD: " + "; ".join(drift))
        self.state["linux_layout"] = "split"
        return ", ".join(f"{w.name} sha256 {sha256(w)}" for w in finals.values())

    # ------------------------------------------------------------ GPU columns
    def nvidia_column_ok(self):
        final, out = self.linux_final(), self.rel / "smoke-linux"
        return (bool(final) and smoke_passed(out / "results.json", final)
                and self.plugin_installed(out / "results.json", "nvidia")
                and self.column_arch_ok(out, ("sm_89",)))

    def column_arch_ok(self, out, arches, *, allow_ptx=False):
        receipt = read_json(out / "results.json") or {}
        installed = receipt.get("installed") or {}
        if installed.get("gpu_arch") in arches:
            # Older native receipts recorded only the selected target. Use the
            # physical device too when the smoke recorded it.
            return installed.get("ptx_selection") is None and (
                installed.get("device_arch") is None or installed["device_arch"] in arches)
        return allow_ptx and ptx_smoke_device(installed, receipt.get("source_commit")) in arches

    def hopper_column_ok(self):
        final, out = self.linux_final(), self.rel / "column-nvidia-hopper"
        return (bool(final) and smoke_passed(out / "results.json", final)
                and self.plugin_installed(out / "results.json", "nvidia")
                and self.column_arch_ok(out, ("sm_90", "sm_90a"), allow_ptx=True))

    def amd_column_ok(self):
        out = self.rel / "column-amd"
        # the amd plugin publishes on its own receipt: the smoke runs on hip too
        final = self.linux_final()
        return (bool(final) and smoke_passed(out / "results.json", final)
                and self.plugin_installed(out / "results.json", "amd")
                and self.column_arch_ok(out, ("gfx942",)))

    def plugin_installed(self, results, package):
        """The receipt installed exactly this release's final plugins beside
        the core, all of them (the box installs what `pip install mojolearn`
        installs), among them `package`'s."""
        plugins = {k: self.split_final(k) for k in PLUGIN_PACKAGES}
        return (all(plugins.values()) and bool(plugins[package])
                and receipt_plugins(results) == {w.name: sha256(w) for w in plugins.values()})

    def column_wheel(self, vendor, name=None):
        """The wheel a column's results are keyed to (ledger, reuse): the
        plugin it installed."""
        return self.split_final("nvidia" if vendor == "cuda" else "amd")

    def column_specs(self):
        return [("nvidia", "cuda", self.nvidia_column_ok, self.rel / "smoke-linux"),
                ("nvidia-hopper", "cuda", self.hopper_column_ok, self.rel / "column-nvidia-hopper"),
                ("amd", "hip", self.amd_column_ok, self.rel / "column-amd")]

    def column_amd_provider(self):
        """release_wheel_smoke.sh's AMD provider (the --gpu-smoke column route): auto, runpod or do. Hot Aisle is the
        gate box's provider only (tools/hotaisle_amd.sh); this route has no Hot Aisle leg, so it is refused here."""
        want = self.args.amd_provider
        if want == "hotaisle":
            raise StepFailed("--amd-provider hotaisle: the --gpu-smoke AMD column (release_wheel_smoke.sh) has no "
                             "Hot Aisle route; the gate's AMD box does (gate-boxes, tools/hotaisle_amd.sh)")
        return want

    def column_legs(self, names=("nvidia", "nvidia-hopper", "amd")):
        """The two GPU wheel columns as detached legs, each only when its
        record for this wheel is not already there and no PASSED column of a
        byte-identical wheel can be taken. The NVIDIA leg carries its GPU walk
        (SMOKE_WALK or --smoke-gpu; the position survives a rerun in
        <columns>/nvidia.gpu); the AMD leg's provider walk (RunPod,
        DigitalOcean) is release_wheel_smoke.sh's own --provider auto."""
        final_path = self.linux_final()
        final = str(final_path or "<final linux wheel>")
        work = self.rel / "columns"
        # Andrew 2026-10-10: identity runs ONCE; a mismatch is a bug to fix, never a reason to rerun.
        # A column is the installed-wheel smoke only (verify against the
        # admitted table). The second identity pass of the changed lanes
        # (--column <selection> --ref-column <Apple column>) is deleted: the
        # table admit already decided NVIDIA == AMD for this source commit.
        legs = []
        for name, vendor, ok, out in self.column_specs():
            if name not in names or ok():
                continue
            if self.smoke_via() == "lq" and name in LQ_COLUMN_BOX:
                leg = ColumnLeg(name, vendor, self.lq_smoke_command(name, vendor, final, out, work),
                                work, out, ok)
            elif self.smoke_via() == "lq" and name == "nvidia-hopper":
                # a Hopper box we hold, reached by ssh; nothing is rented
                leg = ColumnLeg(name, "cuda",
                                ["bash", "tools/release_wheel_smoke.sh", final, "--expected-source-commit", self.commit,
                                 "--out", str(out), "--ssh", self.args.hopper_box,
                                 *self.plugin_args("nvidia")], work, out, ok)
            elif vendor == "cuda":
                arch = "sm_90a" if name == "nvidia-hopper" else "sm_89"
                requested = [g for g in self.args.smoke_gpu.split("|") if g]
                walk = [g for g in requested if g in NVIDIA_WALK[arch]] or NVIDIA_WALK[arch]
                try:
                    at = min(int((work / f"{name}.gpu").read_text()), len(walk) - 1)
                except (OSError, ValueError):
                    at = 0
                leg = ColumnLeg(name, "cuda",
                                ["bash", "tools/release_wheel_smoke.sh", final, "--expected-source-commit", self.commit,
                                 "--out", str(out), "--rent",
                                 *self.plugin_args("nvidia"), "--gpu", walk[at]], work, out, ok)
                leg.walk, leg.at = walk, at
            else:
                leg = ColumnLeg("amd", "hip",
                                ["bash", "tools/release_wheel_smoke.sh", final, "--expected-source-commit",
                                 self.commit, "--out", str(out), "--rent", "--vendor", "hip",
                                 "--provider", self.column_amd_provider(), *self.plugin_args("amd")],
                                work, out, ok)
            keyed = self.column_wheel(vendor, name)
            leg.provenance = dict(schema="mojolearn.release-column-provenance.v1", column=name, vendor=vendor,
                                  wheel=str(keyed) if keyed else final,
                                  wheel_sha256=sha256(keyed) if keyed and not self.dry else None,
                                  source_commit=self.commit, tooling_commit=self.tooling_commit)
            leg.provenance["core_sha256"] = sha256(final_path) if final_path and not self.dry else None
            legs.append(leg)
        return legs

    def smoke_via(self):
        """lq (the default: the boxes we hold, through the lane queue) or rent
        (the old per-architecture rented smoke)."""
        return getattr(self.args, "smoke_via", None) or "lq"

    def hopper_required(self):
        """The Hopper column gates publish-nvidia only when it can run: a held
        Hopper box (--hopper-box), or the old rented route."""
        if not self.gpu_smoke():
            return False
        return self.smoke_via() == "rent" or bool(getattr(self.args, "hopper_box", ""))

    def gpu_smoke(self):
        """--gpu-smoke, the old GPU route (the old package's wheel smokes against its admitted table), is gone
        (2026-12-08: the GPU columns are the core verify in gate-nvidia / gate-amd; main refuses the option). Always
        False, so its column legs below are never launched; they are owed a deletion."""
        return False

    def lq_smoke_command(self, name, vendor, final, out, work):
        """tools/release_lq_smoke.py for one column: the wheels, selection and
        reference columns copied to the box, `lq add --front <box> CMD` of the
        smoke with --local, the result polled, the out directory fetched."""
        box = LQ_COLUMN_BOX[name]
        return [PY, "tools/release_lq_smoke.py", "--box", box, "--tag", f"rel-{self.version}-{name}",
                "--remote-dir", f"/root/release-smoke/{self.version}/{name}", "--out", str(out),
                "--state", str(work / f"{name}.lq.json"),
                "--branch", getattr(self.args, "smoke_branch", None) or "main", "--",
                final, "--expected-source-commit", self.commit, "--vendor", vendor,
                *self.plugin_args("nvidia" if vendor == "cuda" else "amd")]

    def plugin_args(self, package):
        """`--plugin <final plugin>` for the column's smoke, the column's own
        plugin FIRST and then the others: the box installs the core and every
        plugin, as `pip install mojolearn` does."""
        out = []
        for k in (package,) + tuple(k for k in PLUGIN_PACKAGES if k != package):
            plugin = self.split_final(k)
            out += ["--plugin", str(plugin) if plugin else f"<final {SPLIT_PACKAGES[k][1]} wheel>"]
        return out

    NO_GPU_SKIP = ("SKIPPED: the GPU columns are the core verify, run in gate-nvidia and gate-amd on the held boxes "
                   "(the old wheel smokes are gone since d644b934fd)")

    # The three gpu-column steps stay in the graph (each pipeline's checks name them) and run nothing: until
    # d644b934fd, with --gpu-smoke, they ran the old package's wheel smoke against its admitted table.
    def step_gpu_column_nvidia(self):
        return self.NO_GPU_SKIP

    def step_gpu_column_nvidia_hopper(self):
        return self.NO_GPU_SKIP

    def step_gpu_column_amd(self):
        return self.NO_GPU_SKIP

    def run_columns(self, names):
        """Launch (or take) the named columns at once, wait for every one, and
        raise StepFailed naming each that did not PASS."""
        final = self.linux_final()
        if not final and not self.dry:
            raise StepFailed("no final Linux wheel; run linux-pack")
        legs = self.column_legs(names)
        for name in names:
            if not any(l.name == name for l in legs):
                self.say(f"  {name}: PASSED for this wheel (record exists), not rerun")
        for leg in legs:
            self.say(f"  {leg.name}: {leg.describe().strip()}")
        if self.dry:
            if legs:
                self.say(f"  would launch {', '.join(l.name for l in legs)} at once and wait for every one")
            return None
        if legs:
            for leg in legs:
                self.refuse_device_lanes_after_publish("gpu-column-" + leg.name)
            launch_detached(self, legs)
            self.wait_columns(legs)
        failed = []
        for name, vendor, ok, out in self.column_specs():
            label = name
            if name not in names:
                continue
            if ok():
                self.say(f"  {label} column: wheel smoke PASSED against the admitted reference table")
                continue
            leg = next((l for l in legs if l.name == name), None)
            failed.append(f"{label} column missing or not PASSED: {out}"
                          + (f" (exit {leg.exit_code()}, log {leg.log})" if leg else ""))
            self.say(f"  {failed[-1]}")
        if failed:
            raise StepFailed("; ".join(failed) + ". Rerun `release` to relaunch the failed column(s).")
        return True

    def wait_columns(self, legs):
        """Wait for every column leg; walk the NVIDIA leg to its next GPU type
        when RunPod had no stock, and wait again."""
        work = legs[0].workdir
        # the walk runs AT ONCE for a column out of stock, while the others run
        while True:
            again = []
            for l in legs:
                if l.running() or l.exit_code() is None:
                    continue
                walk = getattr(l, "walk", None)
                if (walk and not l.done(self.commit) and l.exit_code() != 0
                        and no_stock(l.log, l.out_dir) and l.at + 1 < len(walk)):
                    l.at += 1
                    self.say(f"  {l.name}: {walk[l.at - 1]} has no stock; trying {walk[l.at]}")
                    l.command[l.command.index("--gpu") + 1] = walk[l.at]
                    work.mkdir(parents=True, exist_ok=True)
                    (work / f"{l.name}.gpu").write_text(str(l.at))
                    again.append(l)
            if again:
                launch_detached(self, again)
                continue
            if not any(l.running() for l in legs):
                return
            self.say("  waiting: " + ", ".join(f"{l.name}={'running' if l.running() else l.exit_code()}"
                                                for l in legs))
            self.sleep(60)

    # ------------------------------------------------------------ publication
    # testpypi-rehearsal, publish-*, finish-line and published: the Python adapter's steps, implemented in
    # bindings/pypi/release_pypi.py (PyPIRelease, a base of this class; ADAPTER_RELEASE_STEPS)
    def smoke_notes(self, platform):
        """{native set: smoke line} for the alpha manifest of a vendor wheel
        whose set had no installed smoke (sm_90a without a held Hopper box)."""
        if platform != "nvidia" or not self.gpu_smoke() or self.hopper_required():
            return {}
        return {arch: HOPPER_NOT_RUN for vendor, arch in release_reuse.LINUX_SETS
                if vendor == "cuda" and arch in ("sm_90", "sm_90a")}

    # ------------------------------------------------------------ the Apple adapter gate
    def apple_adapters_out(self):
        return self.rel / "gate-apple" / "adapters"

    def apple_adapters_ok(self):
        """(ok, why): the installed-wheel adapter smoke PASSED for these macOS wheel bytes."""
        AG = adapter_gate_module()
        w, out = self.macos_wheel(), self.apple_adapters_out()
        reuse = read_json(out / "reuse.json")
        if reuse and w:
            from release_incremental_gate import apple_adapters
            try:
                apple_adapters(reuse, sha256(w))
                return True, 'PASSED: original installed adapters retained with unchanged runtime bytes; changed host qualified'
            except (ValueError, OSError, KeyError, TypeError) as error:
                return False, 'Apple adapter reuse refused: ' + str(error)
        stamp = read_json(out / "wheel.json") or {}
        if not w or stamp.get("wheel_sha256") != sha256(w):
            return False, f"no adapter smoke receipt for this macOS wheel ({out})"
        _, ok, why = AG.judge(out / AG.RECEIPT)
        return ok, why

    #: the Apple installed-runtime qualifier's outer cap (seconds); each unit has its own budget inside it
    APPLE_RUNTIME_SECONDS = int(os.environ.get("MOJOLEARN_APPLE_RUNTIME_SECONDS", "14400"))

    def apple_runtime_out(self):
        return self.rel / "gate-apple" / "runtime-apple"

    def apple_runtime_store(self):
        """The Apple unit store: appended as each unit ends, so a rerun of gate-apple resumes."""
        return self.rel / "gate-apple" / "runtime-units-apple"

    @staticmethod
    def apple_device_class():
        """apple-<chip> (e.g. apple-m2-pro): unit receipts are reused on the same chip only."""
        try:
            brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                   text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            brand = ""
        chip = re.sub(r"[^a-z0-9]+", "-", brand.lower().removeprefix("apple ")).strip("-")
        return "apple-" + (chip or platform.machine())

    def apple_runtime_ok(self):
        """(ok, why): runtime-apple passed for these macOS wheel bytes."""
        w = self.macos_wheel()
        error, cases = self.gate_runtime_error("apple", self.rel / "gate-apple")
        if error:
            return False, error
        report = read_json(self.apple_runtime_out() / "runtime-report.json") or {}
        if not w or (report.get("wheels") or {}).get(Path(w).name) != sha256(w):
            return False, f"runtime-apple ran other wheel bytes ({self.apple_runtime_out()})"
        units = report.get("units") or {}
        return True, (f"runtime-apple PASSED: {cases} installed-runtime cases "
                      f"(units reused={units.get('reused')} run={units.get('run')})")

    def apple_runtime_gate(self):
        """runtime-apple (tools/release_runtime_installed.py run --vendor apple): the public runtime registry
        against the installed macOS wheel, per unit, reusing unchanged units' receipts on this chip."""
        ok, why = self.apple_runtime_ok()
        if ok:
            return why + " (receipt exists)"
        w = self.macos_wheel()
        if not w and not self.dry:
            raise StepFailed("no macOS wheel; run macos-build")
        out = self.apple_runtime_out()
        if out.exists() and not self.dry:
            out.rename(out.with_name(out.name + ".failed-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")))
        # EVERY CORE (2026-11-07): the qualifier runs its units side by side, one per core capped by free
        # memory (qualify_native_runtime_installed.py unit_workers; 0.8.66 ran 73 units one at a time, one
        # process on a 10-core Mac at 25 % busy). It holds the Metal lock once, so no other Metal job shares
        # the GPU, and every Mac slot (the ceiling is half the cores), so the CPU jobs see its real load.
        sys.path.insert(0, str(ROOT / "tools"))
        import mac_slot
        cmd = [PY, str(ROOT / "tools" / "mac_slot.py"), "--wait-timeout", "3600",
               "--slots", str(mac_slot.slot_count()), "metal", "--",
               PY, str(ROOT / "tools" / "release_runtime_installed.py"), "run", "--vendor", "apple",
               "--source-root", str(self.source_checkout(create=not self.dry)), "--source-commit", self.commit,
               "--wheel", str(w or "<macos wheel>"),
               "--python", self.smoke_python() if not self.dry else "python3.12",
               "--device-class", self.apple_device_class(), "--unit-store", str(self.apple_runtime_store()),
               "--timeout", str(self.APPLE_RUNTIME_SECONDS), "--out", str(out)]
        if self.single() and not self.reuse():
            cmd.append("--redo")   # --rebuild-all runs every unit; by default a unit with an unchanged key is reused
        for directory in self.runtime_unit_sources("gate-apple"):
            if directory != self.apple_runtime_store():
                cmd += ["--prior-units", str(directory)]
        if not self.dry:
            out.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.must(cmd, log=self.rel / "gate-apple-runtime.log", what="the Apple installed-runtime qualifier")
        except StepFailed:
            pass  # the report under runtime-apple/ names the failed units; apple_runtime_ok reads it below
        if self.dry:
            return None
        ok, why = self.apple_runtime_ok()
        if not ok:
            raise StepFailed(f"the Apple installed-runtime qualifier did not pass: {why}")
        return why

    def step_gate_apple(self):
        """First THE APPLE COLUMN of the core verify (HARD; CoreVerifyColumns.core_local_column: the metal library of
        the frozen source, under the Metal lock), then the Apple adapter smoke (when adapters ship) and runtime-apple,
        the installed-runtime qualifier, on the macOS wheel. Until d644b934fd the Apple column was the old package's
        record from the installed wheel (tools/identity_wheel_record.py) and the adapter and runtime units were reused
        by the device-check unit plan."""
        identity = self.core_local_column("apple", "gate-apple")
        adapters = self.apple_soft("apple/adapters", self.apple_adapter_gate, self.rel / "gate-apple.log")
        runtime = self.apple_soft("apple/runtime", self.apple_runtime_gate, self.rel / "gate-apple-runtime.log")
        return "; ".join(str(part) for part in (identity, adapters, runtime) if part) or None

    def apple_soft(self, name, run, log):
        """RUN's result, or (a SOFT check failing without --strict) the recorded SOFT FAIL line. A missing macOS
        wheel stays HARD: nothing to ship."""
        try:
            return run()
        except StepFailed as error:
            if str(error).startswith("no macOS wheel") or not release_verdicts.is_soft(name, self.strict()):
                raise
            self.soft_fail("apple", name, str(error), log)
            return f"SOFT FAIL {name}: {error}"

    def apple_adapters_soft_failed(self):
        """True when gate-apple recorded the Apple adapter smoke as a SOFT failure (and not --strict)."""
        return not self.strict() and any(f.get("vendor") == "apple" and f.get("name") == "apple/adapters"
                                         for f in self.soft_failures())

    def apple_adapter_gate(self):
        AG = adapter_gate_module()
        if not AG.enabled():
            return "adapters skipped (MOJOLEARN_RELEASE_ADAPTERS=0: the adapter smoke is off)"
        ok, why = self.apple_adapters_ok()
        if ok:
            return why + " (receipt exists)"
        w = self.macos_wheel()
        if not w and not self.dry:
            raise StepFailed("no macOS wheel; run macos-build")
        out = self.apple_adapters_out()
        if out.exists() and not self.dry:
            out.rename(out.with_name(out.name + ".failed-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")))
        venv = out / "venv"
        base = self.smoke_python() if not self.dry else "python3.12"
        for k, cmd in enumerate(AG.venv_commands(base, venv, [w or "<macos wheel>"])):
            self.must(cmd, log=out / f"adapter-venv-{k}.log", what="the Apple adapter smoke venv")
        if not self.dry:
            write_json(out / "wheel.json", dict(wheel=Path(w).name, wheel_sha256=sha256(w)))
        self.must([PY, str(ROOT / "tools" / "mac_slot.py"), "--wait-timeout", "3600", "metal", "--",
                   *AG.smoke_command("apple", venv, out, runner_python=PY)],
                  log=self.rel / "gate-apple.log", what="the Apple adapter smoke")
        if self.dry:
            return None
        ok, why = self.apple_adapters_ok()
        if not ok:
            raise StepFailed(f"the Apple adapter smoke did not pass: {why} ({out / AG.RECEIPT})")
        return why

    def shipped_ptx_leg(self):
        """record_ptx_proof's arguments for the leg whose PTX set this freeze
        shipped: the leg taken (its original build) or the leg built here."""
        name = "%s-%s" % release_reuse.PTX_SET
        doc = self.admitted_leg(name)
        if doc:
            return dict(leg_name=name, built_from=doc["built_from"], release_build=doc["release_build"],
                        set_identity=doc.get("original_set_identity"), tooling_digest=doc.get("tooling_digest"))
        prov = read_json(self.rel / "legs" / f"{name}.provenance.json")
        if prov and prov.get("release_build") and prov.get("source_commit") == self.commit:
            return dict(leg_name=name, built_from=prov["source_commit"], release_build=prov["release_build"],
                        set_identity=prov.get("set_identity"), tooling_digest=prov.get("tooling_digest"))
        return None

    def release_provenance(self):
        legs = {}
        for v, a in release_reuse.LINUX_SETS:
            name = f"{v}-{a}"
            doc = self.admitted_leg(name)
            prov = read_json(self.rel / "legs" / f"{name}.provenance.json")
            if doc:
                legs[name] = dict(origin="taken", built_from=doc["built_from"], admitted_for=doc["admitted_for"],
                                  because=doc["because"], set_identity_digest=doc["set_identity_digest"])
            elif prov:
                legs[name] = dict(origin="built", source_commit=prov.get("source_commit"),
                                  tooling_commit=prov.get("tooling_commit"), tooling_digest=prov.get("tooling_digest"),
                                  overlay=prov.get("overlay"),
                                  set_identity_digest=(prov.get("set_identity") or {}).get("digest"))
        cols = {name: read_json(self.rel / "columns" / f"{name}.provenance.json")
                for name, _, _, out in self.column_specs()}
        return dict(schema="mojolearn.release-provenance.v1", version=self.version, source_commit=self.commit,
                    tooling_commit=self.tooling_commit, earlier_commits=self.state.get("earlier_commits", []),
                    published=self.published_platforms(), legs=legs, columns=cols)

    # ------------------------------------------------------------ the release gate
    def candidate_gate_wheels(self, vendor):
        packages = ['linux', vendor]
        wheels = []
        for package in packages:
            path = self.split_final(package)
            if not path:
                if not self.dry:
                    raise StepFailed('candidate gate requires the packed '+package+' wheel')
                path = self.rel/'linux/final'/f'{SPLIT_PACKAGES[package][1]}-{self.version}-py3-none-manylinux_2_28_x86_64.whl'
            wheels.append(Path(path))
        return wheels

    def candidate_gate_identity(self, vendor):
        import candidate_wheel_install as C
        wheels = self.candidate_gate_wheels(vendor)
        if self.dry:
            return dict(source='candidate', version=self.version, vendor=vendor,
                        source_commit=self.commit, release_modes=list(self.release_modes),
                        wheels={path.name: 'DRY-RUN' for path in wheels})
        key = (vendor, self.version, self.commit, tuple((str(path), path.stat().st_size,
               path.stat().st_mtime_ns, path.stat().st_ctime_ns) for path in wheels))
        cache = getattr(self, '_candidate_gate_identities', {})
        if key not in cache:
            cache[key] = C.identity(C.build_manifest(self.version, vendor, wheels, self.commit))
            self._candidate_gate_identities = cache
        identity = cache[key]
        if release_reuse.record_modes(identity) != self.release_modes:
            raise StepFailed('candidate wheel release modes differ from the selected release modes')
        return identity

    def gate_out(self, vendor):
        identity = self.candidate_gate_identity(vendor)
        stamp = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        # A new profile must not overwrite an earlier full-campaign outcome.
        return self.rel / f"gate-{vendor}" / (stamp + "-release-light-v1")

    def gate_ok(self, vendor, measure=None):
        """(ok, why): the gate report that came home for this version and vendor says PASS, and (measure) the
        measurement smoke's summary passes. measure=None (default): the smoke only under --strict; otherwise the
        verdict is HARD-only and the smoke, which the one gate job runs last, is recorded when it lands
        (judge_measure_smoke). measure=False judges the gate job's HARD part alone."""
        if measure is None:
            measure = self.strict()
        try:
            identity = self.candidate_gate_identity(vendor)
            output = self.gate_out(vendor)
        except (StepFailed, OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            return False, 'candidate artifacts are not ready: '+str(error)
        # THE GATE JOB IS THE DEVICE CHECKS ONLY (2026-12-08): identity is the vendor's core verify columns, judged
        # by core_column_ok in the same step (box_step_owed, core_box_columns). Until d644b934fd the job also recorded
        # the old package's identity columns from the wheels (--identity-columns, judged by single_gate_ok).
        doc = read_json(output / "gate-smoke.json")
        if not doc:
            return False, f"no gate report at {output / 'gate-smoke.json'}"
        from release_incremental_gate import SCHEMA as incremental_schema, errors as incremental_errors
        if doc.get('schema') == incremental_schema:
            errors = incremental_errors(doc, identity)
            return (False, '; '.join(errors)) if errors else (True,
                'PASS: unchanged runtime and adapter evidence retained; changed host and verifier boundaries qualified')
        from release_gate_reuse import SCHEMA as component_schema, errors as component_errors
        if doc.get('schema') == component_schema:
            errors = component_errors(doc, identity)
            return (False, '; '.join(errors)) if errors else (True,
                'PASS: retained 11 correctness and 24 autograd records; final installed verifier and all three adapters passed')
        if doc.get('input_mode') != 'candidate' or doc.get('candidate') != identity:
            return False, 'gate report does not identify these candidate wheel hashes and source'
        if doc.get("version") != self.version or doc.get("vendor") != vendor:
            return False, f"the gate report is for {doc.get('vendor')} {doc.get('version')}"
        runner_ok, runner_why = gate_runner_verified(output, identity.get("source_commit"))
        if not runner_ok:
            return False, runner_why
        sys.path.insert(0, str(ROOT / "tools"))
        from gate_smoke_box import gate_verdict
        verdict, why = gate_verdict(doc)
        if verdict != "PASS" or doc.get("verdict") != "PASS":
            return False, f"verdict {verdict}: " + "; ".join(why or doc.get("verdict_reasons") or [])
        if adapter_gate_module().enabled() and doc.get("adapters_enabled") is False:
            return False, "the gate ran without its adapter smoke, but this release ships the adapters"
        from release_requirement_receipts import candidate_gate_errors
        errors = candidate_gate_errors(doc, identity)
        if errors:
            return False, "; ".join(errors)
        from release_gate_profiles import profile, LIGHT
        if profile(doc) == LIGHT:
            # the measurement smoke runs last in every gate job (release_gate_job.sh phase measuresmoke, unconditional)
            smoke = measure_smoke_errors(output) if measure else []
            soft = [("measuresmoke", "; ".join(smoke), measure_smoke_summary(output))] if smoke else []
            runtime, cases = self.gate_runtime_error(vendor, output)
            if runtime:
                soft.append(("runtime", runtime, Path(output) / f"runtime-{vendor}" / "runtime-report.json"))
            # the measurement smoke and the runtime qualifier are SOFT (tools/release_verdicts.py) unless --strict
            errors, softened = self.soft_judge(vendor, [], soft)
            if errors:
                return False, "; ".join(errors)
            return True, (f"PASS: 11 installed correctness records, 24 autograd entries, three adapter phases, "
                          f"{cases} installed-runtime cases; "
                          f"elapsed {doc['budget']['elapsed_seconds']:.1f}s (no performance campaign)"
                          + ("; SOFT FAIL (fix lanes owed): " + ", ".join(softened) if softened else ""))
        m = doc["measure"]
        return True, f"PASS historical performance campaign: {m['expected']} measured lines"

    #: gate_ok's reason prefix for a gate whose smoke passed and whose installed-runtime qualifier did not
    RUNTIME_GATE_FAILED = "runtime qualifier "

    @staticmethod
    def gate_runtime_error(vendor, output):
        """(error or None, cases): the gate job's installed-runtime qualifier report under OUTPUT.

        0.8.65: the gate printed PASS while runtime-<vendor>/runtime-report.json said "failed" (the
        qualifier had timed out at 12-23%). The box job keeps the smoke's verdict; the release judges both,
        so a failed, stopped or missing qualifier fails the gate and names the report."""
        path = Path(output) / f"runtime-{vendor}" / "runtime-report.json"
        report = read_json(path)
        if not report:
            return f"{Release.RUNTIME_GATE_FAILED}left no report at {path}", None
        if report.get("status") != "passed" or report.get("exit_code") != 0:
            stop = report.get("timed_out") or {}
            partial = report.get("partial_tests") or {}
            detail = (f"stopped by its {stop.get('kind')} timeout after {stop.get('elapsed_s')} s "
                      f"({partial.get('passed')}/{partial.get('total')} finished tests passed)" if stop
                      else str(report.get("error") or report.get("qualifier_error") or "")[:300])
            return f"{Release.RUNTIME_GATE_FAILED}status {report.get('status')} in {path}: {detail}", None
        return None, report.get("cases")

    def run_gate(self, vendor):
        """THE ONE BOX JOB OF A VENDOR (tools/ops/release_gate.py): device checks, runtime qualifier, then LAST the
        measurement smoke (the vendor's core verify columns follow it in the same step: step_gate) (Andrew 2026-11-08: "run immediately after the verification and
        not be something separate"). The step's verdict is HARD-only and final as soon as the job's HARD parts are
        home (release_gate.py --until hard returns at the job's hard-done upload, the box still running the
        smoke), so identity-admit never waits on the smoke; its summary is recorded SOFT whenever it lands
        (follow_measure_smoke: a background `release_gate.py await-final`; boxes-down and record wait for it).
        --strict: the step waits for the final upload and a failed smoke stops it, as before. A job whose HARD
        part already passed is not launched again."""
        run_id = None
        if not self.dry and ledger_on(self):
            # a partial release-like object only (ledger_on is off for every release): the gate consults no ledger
            self.readiness_status(write=True)
            run_id = self.readiness().begin("candidate-" + vendor)
        ok, why = self.gate_ok(vendor)
        if ok:
            if not self.dry:
                self.record_candidate_requirement(vendor, run_id)
                if not self.strict():
                    why += self.follow_measure_smoke(vendor)
            return why
        job_ok, job_why = self.gate_ok(vendor, measure=False)
        if job_why.startswith(self.RUNTIME_GATE_FAILED):
            # The smoke passed and the qualifier ran: relaunching would only rerun green work. A qualifier
            # failure is fixed in code and qualified at the next freeze.
            raise StepFailed(f"the {vendor} release gate did not pass: {job_why}")
        work = self.rel / "gates"
        output = self.gate_out(vendor)
        if not job_ok:
            self.launch_gate_job(vendor, run_id, work, output)
            if self.dry:
                return None
            job_ok, job_why = self.gate_ok(vendor, measure=False)
            if not job_ok:
                report = output / "gate-smoke.json"
                if run_id and report.is_file():
                    self.readiness().record(run_id, "failed", [report], job_why, 1, 5, 0, failed=1)
                raise StepFailed(f"the {vendor} release gate did not pass: {job_why}")
            exited = getattr(self, "_box_exit", {}).pop(vendor, None)
            if exited:
                self.soft_fail(vendor, "box-exit", exited + " (its HARD parts passed)", work / f"gate-{vendor}.log")
        if self.dry:
            return None
        if not self.strict():
            # THE VERDICT IS FINAL: the smoke's summary is recorded when it lands, before boxes-down and record
            self.record_candidate_requirement(vendor, run_id, executed=True)
            return job_why + self.follow_measure_smoke(vendor)
        # --strict: the smoke is part of the verdict (the final upload is home: --until final, or await it here)
        self.await_measure_smoke(vendor)
        ok, why = self.gate_ok(vendor, measure=True)
        if not ok:
            if run_id:
                reports =[p for p in (measure_smoke_summary(output), work / f"gate-{vendor}.log") if p.is_file()]
                if reports:
                    self.readiness().record(run_id, "failed", reports, why, 1, 5, 0, failed=1)
            raise StepFailed(f"the {vendor} release gate did not pass: {why}")
        self.record_candidate_requirement(vendor, run_id, executed=True)
        return why

    # ------------------------------------------------------------ the measurement smoke, after the verdict
    def smoke_fetch_marks(self, vendor):
        """(pid file, done file, log) of VENDOR's background await-final: by vendor only, so the keeper's tick
        reads them without hashing the candidate wheels (gate_out)."""
        work = self.rel / "gates"
        return (work / f"measuresmoke-fetch-{vendor}.pid", work / f"measuresmoke-fetch-{vendor}.done",
                work / f"measuresmoke-fetch-{vendor}.log")

    def smoke_fetch_paths(self, vendor):
        """(gate job --state, pid file, done file, log) of VENDOR's background await-final."""
        return (self.rel / "gates" / f"{vendor}-{self.gate_out(vendor).name}.job.json", *self.smoke_fetch_marks(vendor))

    def smoke_fetch_cmd(self, vendor):
        state, _, _, _ = self.smoke_fetch_paths(vendor)
        return [PY, "tools/ops/release_gate.py", "await-final", "--state", str(state),
                "--out", str(self.gate_out(vendor))]

    def smoke_fetch_alive(self, vendor):
        """True while VENDOR's background await-final runs (its pid lives and its done file is not written)."""
        try:
            pid, done, _ = self.smoke_fetch_marks(vendor)
            if done.is_file() or not pid.is_file():
                return False
            os.kill(int(pid.read_text().strip()), 0)
            return True
        except (OSError, ValueError, StepFailed, KeyError, AttributeError, TypeError):
            return False   # a partial Release (no release dir) or no live fetch

    def smoke_pending_vendors(self):
        """The vendors whose box still runs the measurement smoke for this release (the keeper holds them)."""
        if getattr(self, "dry", False):
            return set()
        return {v for v in GATE_VENDORS if self.smoke_fetch_alive(v)}

    def start_smoke_fetch(self, vendor):
        """The background `release_gate.py await-final` of VENDOR's gate job (detached; it outlives this process,
        its rc lands in the done file, so a resumed release sees whether it ended)."""
        state, pid, done, log = self.smoke_fetch_paths(vendor)
        log.parent.mkdir(parents=True, exist_ok=True)
        done.unlink(missing_ok=True)
        cmd = ["/bin/sh", "-c", '"$@" >> "$MOJOLEARN_SMOKE_FETCH_LOG" 2>&1; echo $? > "$MOJOLEARN_SMOKE_FETCH_DONE"',
               "sh", *[str(c) for c in self.smoke_fetch_cmd(vendor)]]
        self.say(f"  the {vendor} measurement smoke runs on the box after the verdict: brought home in the "
                 f"background ({' '.join(shlex.quote(str(c)) for c in self.smoke_fetch_cmd(vendor))}; log {log})")
        child = self.spawn(cmd, dict(os.environ, MOJOLEARN_SMOKE_FETCH_LOG=str(log),
                                     MOJOLEARN_SMOKE_FETCH_DONE=str(done)))
        pid.write_text(str(child) + "\n")

    def follow_measure_smoke(self, vendor):
        """After the gate step's HARD verdict: the smoke's summary judged now when it is home, else (its box job
        still running it) the background fetch started; the step line's '; measurement smoke ...' tail."""
        try:
            state, _, _, log = self.smoke_fetch_paths(vendor)
            output = self.gate_out(vendor)
        except (StepFailed, OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            return ""   # no candidate here: nothing of this release ran on a box
        if measure_smoke_summary(output).is_file():
            return "; measurement smoke " + self.judge_measure_smoke(vendor)
        if not state.is_file():
            # no job left to bring it: settle_measure_smoke judges it (SOFT) if the one gate job ran here
            return ""
        if not self.smoke_fetch_alive(vendor):
            self.start_smoke_fetch(vendor)
        return f"; measurement smoke running on the box (recorded when it lands; {log.name})"

    def judge_measure_smoke(self, vendor):
        """The smoke's summary under VENDOR's gate out: 'N/M recipes PASS', or recorded as a SOFT failure in
        soft-failures.json (and so in the evidence set); under --strict a failure raises StepFailed."""
        output = self.gate_out(vendor)
        errors = measure_smoke_errors(output)
        if not errors:
            return measure_smoke_note(output) + " PASS"
        hard, _ = self.soft_judge(vendor, [], [("measuresmoke", "; ".join(errors), measure_smoke_summary(output))])
        if hard:
            raise StepFailed(f"the {vendor} measurement smoke did not pass: " + "; ".join(hard))
        return "SOFT FAIL (recorded in soft-failures.json): " + "; ".join(errors)[:300]

    def await_measure_smoke(self, vendor):
        """Block until VENDOR's smoke summary is home: a running background fetch is waited for; a gate job
        whose --state remains (its final not yet home) is awaited in the foreground."""
        state, _, _, log = self.smoke_fetch_paths(vendor)
        if self.dry or measure_smoke_summary(self.gate_out(vendor)).is_file():
            return
        waited = 0
        while self.smoke_fetch_alive(vendor):
            if waited % 600 == 0:
                self.say(f"  waiting for the {vendor} measurement smoke to come home ({log})")
            time.sleep(self.SMOKE_POLL_S)
            waited += self.SMOKE_POLL_S
        if not measure_smoke_summary(self.gate_out(vendor)).is_file() and state.is_file():
            rc = self.run(self.smoke_fetch_cmd(vendor), log=log.with_suffix(".foreground.log"))
            if rc != 0:
                self.say(f"  the {vendor} gate job's final upload: await-final exited {rc}")

    #: how often a step that waits for a background smoke fetch looks at it
    SMOKE_POLL_S = 30

    def settle_measure_smoke(self, step):
        """Before STEP (boxes-down: the box may still run it; record: the evidence set carries it): every vendor's
        smoke whose gate job ran here is home and judged (SOFT), waiting for its background fetch."""
        if self.dry:
            return []
        done = []
        for vendor in GATE_VENDORS:
            try:
                state, pid, _, _ = self.smoke_fetch_paths(vendor)
                output = self.gate_out(vendor)
            except (StepFailed, OSError, ValueError, KeyError, zipfile.BadZipFile):
                continue
            # the one gate job ran here (its hard-done marker came home) or its fetch was started
            if not ((output / "gate-hard.json").is_file() or state.is_file() or pid.is_file()):
                continue
            self.await_measure_smoke(vendor)
            done.append(f"{vendor} measurement smoke " + self.judge_measure_smoke(vendor))
        for line in done:
            self.say(f"  {step}: {line}")
        return done

    def launch_gate_job(self, vendor, run_id, work, output):
        # plan item 4 (plan POST_0863_RELEASE_TOOLING (git history)): one persisted box job per vendor through the
        # supported wrappers (tools/nvidia_central.sh submit, tools/do_amd_steward.sh run) that builds the eight
        # autograd executables on the box and runs the gate there; nothing outside this repository
        cmd = [PY, "tools/ops/release_gate.py", vendor, self.version, "--source-commit", self.commit,
               "--source-tree", str(self.source_checkout(create=not self.dry)),
               "--out", str(output), "--state", str(work / f"{vendor}-{output.name}.job.json"),
               "--profile", "release-light-v1", "--max-wait-hours", "72",
               # the job runs the measurement smoke last: return once its HARD parts are home, unless --strict
               "--until", "final" if self.strict() else "hard"]
        for wheel in self.candidate_gate_wheels(vendor):
            cmd += ['--candidate-wheel', str(wheel)]
        prior = self.gate_autograd_prior(vendor)
        if prior:
            cmd += ["--autograd-prior", str(prior)]  # the build reuses each proven-unchanged binary
        runtime_prior = self.gate_runtime_prior(vendor) if not self.dry else None
        if runtime_prior:
            cmd += ["--runtime-prior", str(runtime_prior)]  # unit receipts the qualifier may reuse
        if not adapter_gate_module().enabled():
            cmd.append("--no-adapters")  # no adapters ship: the gate records its adapter stage as disabled
        # no identity arguments (2026-12-08): the vendor's columns are the core verify, run after this job (step_gate)
        if vendor == "amd":
            # the held AMD box's own wrapper (DigitalOcean or Hot Aisle; release_gate.py keeps it in its --state)
            held = (self.held_boxes().get("amd") or {}) if hasattr(self, "state") else {}
            if held.get("provider") == "hotaisle":
                cmd += ["--box-wrapper", self.amd_script("hotaisle")]
        self.refuse_device_lanes_after_publish("gate-" + vendor)
        if not self.dry:
            work.mkdir(parents=True, exist_ok=True)
        try:
            with self.box_job(vendor):
                self.must(cmd, log=work / f"gate-{vendor}.log", what=f"the {vendor} release gate box job")
        except StepFailed as error:
            if not self.strict():
                # FAIL SOFT (Andrew 2026-11-08): the job runs every phase to the end and its results come home
                # whatever it exited (tools/ops/release_gate.py bring_home); run_gate judges their HARD parts next
                self._box_exit = dict(getattr(self, "_box_exit", {}), **{vendor: str(error)})
                self.say(f"  the {vendor} gate box job: {error}; judging the results home by their HARD parts")
                return
            reports = [p for p in (output / "gate-smoke.json", work / f"gate-{vendor}.log") if p.is_file()]
            if run_id and reports:
                self.readiness().record(run_id, "failed", reports, str(error), 1, 5, 0, failed=1)
            raise
        if self.dry:
            # the job submission the command makes, wrapper by wrapper (nothing runs)
            for line in release_gate_module().Runner(release_gate_module().parse(cmd[2:])).dry_lines():
                self.say("    would: " + line)

    def runtime_unit_sources(self, gate):
        """Every retained directory of installed-runtime unit receipts under GATE (gate-nvidia, gate-amd,
        gate-apple) of every version and freeze in the release state root: the unit stores the jobs append
        to (runtime-units-<class>/) and the per-run receipts (runtime-*/qualify/units/)."""
        found = []
        for root in self.state_roots():   # the releases' and the measurement builds' states (one content, one run)
            found += sorted(root.glob(f"*/*/{gate}/*/runtime-units-*")) + sorted(root.glob(f"*/*/{gate}/runtime-units-*"))
            found += sorted(root.glob(f"*/*/{gate}/*/runtime-*/qualify/units"))
            found += sorted(root.glob(f"*/*/{gate}/runtime-*/qualify/units"))
        return [p for p in found if p.is_dir()]

    def gate_runtime_prior(self, vendor):
        """A staged directory of the newest passing unit receipt per (device class, unit) for this gate's
        qualifier runs (VENDOR, and cpu on the NVIDIA job), or None when there is none
        (docs/release/RUNTIME_QUALIFICATION.md). Staged anew per launch; the originals stay where they are."""
        import runtime_qualifier_units as units
        vendors = (vendor, "cpu") if vendor == "nvidia" else (vendor,)
        destination = self.rel / "gates" / ("runtime-prior-%s-%s" % (vendor, dt.datetime.now(
            dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
        staged = units.stage_prior(self.runtime_unit_sources(f"gate-{vendor}"), destination, vendors)
        if staged:
            self.say(f"  {staged} runtime unit receipt(s) staged for reuse: {destination}")
        return destination if staged else None

    def gate_autograd_prior(self, vendor):
        """A complete retained autograd set the gate job's build may reuse: --gate-autograd-root/<vendor>
        when it holds one, else the newest earlier gate's built set of this version (any freeze)."""
        root = getattr(self.args, 'gate_autograd_root', None)
        candidates = [Path(root) / vendor] if root else []
        candidates += sorted(self.base.glob(f"*/gate-{vendor}/*/autograd-bin"),
                             key=lambda p: (p / "build-manifest.json").stat().st_mtime
                             if (p / "build-manifest.json").is_file() else 0, reverse=True)
        for directory in candidates:
            doc = read_json(directory / "build-manifest.json") or {}
            if doc.get("state") == "built" and doc.get("vendor") == vendor:
                return directory
        return None

    def gate_waiver(self, vendor):
        """The owner's --owner-waiver reason when it waives this vendor's candidate
        gate (prefix `candidate-`), logged in the release state; else None."""
        path = getattr(self.args, "owner_waiver", None)
        if not path:
            return None
        waiver = json.loads(Path(path).read_text())
        if not any(("candidate-" + vendor).startswith(p) for p in waiver.get("prefixes", [])):
            return None
        self.state.setdefault("owner_waivers", []).append(dict(
            approved_by=waiver["approved_by"], reason=waiver["reason"], waived=["gate-" + vendor], at=now()))
        return f"WAIVED by owner ({waiver['approved_by']}): {waiver['reason']}"

    def candidate_verdict(self, vendor):
        """(ok, why) of one vendor's candidate gate: its PASS report, or the owner's
        --owner-waiver for candidate-<vendor> (logged in the release state)."""
        why = self.gate_waiver(vendor)
        return (True, why) if why else self.gate_ok(vendor)

    def publication_gate(self, stage=None, vendors=None, platform=None, wheel=None):
        """The gate of the steps after identity-admit (testpypi-rehearsal, publish-*, record).

        THE IDENTITY ADMIT IS THE ONE CHECK OF A RELEASE (Andrew 2026-11-07, "never-ending verification"; the core
        verify's admission since 2026-12-08): no step after identity-admit evaluates or consults the requirements
        ledger. They ship what identity-admit admitted: its written record (state identity_admitted,
        <core-verify>/admitted.json: every column's receipt, the compares, the references' sha256 and the sha256 of
        every wheel as gated) and the candidate gates' PASS reports. PLATFORM's WHEEL must be the admitted bytes (no
        repack: the references are compiled into the libraries of the frozen source)."""
        vendors = GATE_VENDORS if vendors is None else vendors
        reasons = [f"candidate gate {vendor}: {why}" for vendor in vendors
                   for ok, why in [self.candidate_verdict(vendor)] if not ok]
        admitted = self.admitted()
        if not admitted:
            reasons.append(f"identity-admit has no admission of {self.commit[:12]}: run identity-admit")
        elif wheel is not None and platform in (admitted.get("wheels") or {}) and not self.dry:
            got = sha256(wheel)
            want = admitted["wheels"][platform]
            if got != want:
                reasons.append(f"{Path(wheel).name} (sha256 {got[:12]}) is not the wheel identity-admit "
                               f"admitted for {platform} ({want[:12]})")
        return not reasons, reasons

    def admitted_facts(self):
        """What identity-admit admitted, as the publisher binds it: the version, the frozen commit, the references'
        sha256, and the sha256 of every wheel it admitted (its record, never the ledger)."""
        admitted = self.admitted() or {}
        wheels = dict(admitted.get("wheels") or {})
        return dict(schema="mojolearn.release-admitted-facts.v1", version=self.version, source_commit=self.commit,
                    admitted_commit=admitted.get("commit"), table_sha256=admitted.get("table_sha256"),
                    wheels=wheels, admitted_at=admitted.get("at"))

    def admitted_wheels(self):
        """{platform: sha256} of every wheel a publish step ships (split_final, macos_wheel), as built and gated:
        written into identity-admit's record for the publish steps to compare."""
        out = {}
        for platform in SPLIT_PACKAGES:
            try:
                path = self.split_final(platform)
            except (StepFailed, OSError, ValueError):
                path = None
            if path and Path(path).is_file():
                out[platform] = sha256(path)
        try:
            wheel = self.macos_wheel()
        except (StepFailed, OSError, ValueError):
            wheel = None
        if wheel and Path(wheel).is_file():
            out["macos"] = sha256(wheel)
        return out

    def release_gate(self, stage=None, vendors=GATE_VENDORS):
        """THE ONE GATE PREDICATE (plan item 2): the candidate gates of VENDORS and
        every required readiness row of STAGE (all stages when None), after the
        evidence that already exists is admitted. step_gate_<vendor> (through
        candidate_verdict), the publish preflight and the release record all
        decide with it. (ready, blocked reasons)."""
        reasons = [f"candidate gate {vendor}: {why}" for vendor in vendors
                   for ok, why in [self.candidate_verdict(vendor)] if not ok]
        if reasons:
            return False, reasons  # as before: a missing candidate gate blocks before the ledger is read
        rows = self.readiness_status(write=not self.dry and not self.readonly)
        ready, blocked = self.waived(release_requirements.gate_rows(rows, stage))
        return not reasons and ready, reasons + ([] if ready else blocked)

    def step_gate(self, vendor):
        """The vendor's gate job (run_gate: the device checks), then THE VENDOR'S CORE VERIFY COLUMNS on the same held
        box (CoreVerifyColumns.core_box_columns: NVIDIA sm_89 and the PTX column sm_80, AMD gfx942). gate-nvidia and
        gate-amd run at once, each on its own box. An owner's --owner-waiver of the candidate gate waives the device
        checks only, never a column."""
        ok, why = self.candidate_verdict(vendor)
        if not ok:
            owed = (self.state.get("box_owed") or {}).get(vendor)
            if owed and vendor not in self.held_boxes() and not self.dry:
                raise StepFailed("owed: %s: gate-boxes found no box (%s at %s); every column admissible so far is "
                                 "kept for this frozen source: rerun the release when the provider has stock and only "
                                 "%s runs" % (vendor, str(owed.get("why"))[:300], owed.get("at"), vendor))
            why = self.run_gate(vendor)
        core = self.core_box_columns(vendor)
        return "; ".join(str(part) for part in (why, core) if part) or None

    def step_gate_nvidia(self):
        return self.step_gate("nvidia")

    def step_gate_amd(self):
        return self.step_gate("amd")

    # ------------------------------------------------------------ the gate boxes (ORCHESTRATOR ONLY)
    #: the gate lane whose tree the NVIDIA box jobs run in (tools/ops/release_gate.py LANE)
    BOX_LANE = "release-gate"
    #: the AMD droplet's first lease (minutes; RUNBOOK 0.8.65 section 11) and its renewal while a box step is pending
    AMD_LEASE_MIN = 240
    AMD_RENEW_MIN = 120
    AMD_RENEW_EVERY_S = 85 * 60   # renewed with margin before the 120-minute extension runs out
    #: one NVIDIA hold's on-box ceiling (nvidia_central.sh `sh` gives a command 4 h); the keeper renews it
    HOLD_MAX_S = 3 * 3600 + 1800
    KEEPER_TICK_S = 60
    clock = staticmethod(time.time)
    box_popen = staticmethod(subprocess.Popen)

    @staticmethod
    def nvc():
        return os.environ.get("MOJOLEARN_RELEASE_NVC", "tools/nvidia_central.sh")

    @staticmethod
    def do_amd():
        return os.environ.get("MOJOLEARN_RELEASE_DO_AMD", "tools/do_amd_steward.sh")

    @staticmethod
    def ha_amd():
        return os.environ.get("MOJOLEARN_RELEASE_HOTAISLE_AMD", "tools/hotaisle_amd.sh")

    @staticmethod
    def box_persist():
        return os.environ.get("MOJOLEARN_RELEASE_BOX_PERSIST", "tools/box_persist.py")

    @staticmethod
    def nvc_state_root():
        return Path(os.environ.get("MOJOLEARN_DEVPOD_STATE") or os.path.expanduser("~/mojolearn-evidence/devpods"))

    @staticmethod
    def do_state():
        return Path(os.environ.get("MOJOLEARN_STEWARD_DO_STATE")
                    or os.path.expanduser("~/mojolearn-evidence/do-amd-steward"))

    @staticmethod
    def orchestrator():
        return os.environ.get("MOJOLEARN_ORCHESTRATOR") == "1"

    def nvc_live(self):
        """The shared NVIDIA pods up now (tools/nvidia_central.sh live_pods: a state.env per pod key)."""
        return [k for k in ("nvc1", "nvc2", "nvc3") if (self.nvc_state_root() / k / "state.env").is_file()]

    def do_droplet(self):
        """The DigitalOcean droplet id of the live AMD steward, or None."""
        env = self.do_state() / "state.env"
        try:
            m = re.search(r"^DROPLET_ID=['\"]?([0-9]+)", env.read_text(), re.M)
        except OSError:
            return None
        return m.group(1) if m else "unknown"

    # ------------------------------------------------------------ THE AMD BOX PROVIDERS (lane hotaisle-restore-1)
    #: Andrew 2026-12-01: "lets restore hot aisle" (no MI300X on DigitalOcean for three days). The gate's AMD box comes
    #: from DigitalOcean (tools/do_amd_steward.sh) and, when it has none, from Hot Aisle (tools/hotaisle_amd.sh: a 1x
    #: MI300X VM, the same commands: stock, up, extend, run, ssh, down). --amd-provider / MOJOLEARN_AMD_PROVIDER: do or
    #: hotaisle pins one; auto (and runpod, a --gpu-smoke column route only) walks this order. The record of the held
    #: box keeps its ref under "droplet" (a droplet id or a VM deployment id) and its "provider" (absent: do).
    AMD_BOX_ORDER = ("do", "hotaisle")

    @staticmethod
    def ha_state():
        return Path(os.environ.get("MOJOLEARN_HOTAISLE_STATE")
                    or Release.nvc_state_root() / "hotaisle-amd")

    def amd_box_providers(self):
        want = getattr(self.args, "amd_provider", None) or "auto"
        return [want] if want in self.AMD_BOX_ORDER else list(self.AMD_BOX_ORDER)

    def amd_script(self, provider):
        return self.ha_amd() if provider == "hotaisle" else self.do_amd()

    def amd_state_env(self, provider):
        return (self.ha_state() if provider == "hotaisle" else self.do_state()) / "state.env"

    def amd_live_ref(self, provider):
        """The ref of PROVIDER's live AMD box (a droplet id, a Hot Aisle VM deployment id), or None."""
        if provider != "hotaisle":
            return self.do_droplet()
        try:
            m = re.search(r"^VM_REF=['\"]?([A-Za-z0-9_.-]+)", self.amd_state_env(provider).read_text(), re.M)
        except OSError:
            return None
        return m.group(1) if m else "unknown"

    def amd_live(self):
        """(provider, ref) of the first live AMD box among this run's providers, or (None, None)."""
        for provider in self.amd_box_providers():
            ref = self.amd_live_ref(provider)
            if ref:
                return provider, ref
        return None, None

    def amd_env(self, provider):
        """A Hot Aisle up/extend/down: the orchestrator flag and the VM's owner and task labels (its description
        mojolearn:<owner>:<task>:<utc>; down refuses another owner's VM). DigitalOcean: nothing, as before."""
        if provider != "hotaisle":
            return None
        # a measurement build's version carries "+" ("0.9.1.dev0+f2929bd12ddd"), which a box label refuses
        owner = "release-" + re.sub(r"[^A-Za-z0-9_.-]", "-", self.version)
        return dict(MOJOLEARN_ORCHESTRATOR="1", MOJOLEARN_RENTAL_OWNER=owner,
                    MOJOLEARN_RENTAL_TASK=f"gate-amd-{self.commit[:12]}")

    def selected_steps(self):
        return getattr(self, "selected", None) or self.STEPS

    def waiver_covers(self, row):
        """True when the owner's --owner-waiver names ROW by prefix (read only; nothing is logged)."""
        path = getattr(self.args, "owner_waiver", None)
        if not path:
            return False
        try:
            prefixes = json.loads(Path(path).read_text()).get("prefixes", [])
        except (OSError, ValueError):
            return False
        return any(row.startswith(p) for p in prefixes)

    def box_step_owed(self, step):
        """Why box step STEP still has work to do on its box, or None."""
        if step.startswith("gate-"):
            vendor = step[len("gate-"):]
            if self.waiver_covers("candidate-" + vendor):
                return None
            # the gate job's device checks and the vendor's core verify columns (CoreVerifyColumns), both on its box
            ok, why = self.gate_ok(vendor)
            if not ok:
                return why
            owed = [w for c in self.vendor_columns(vendor) for k, w in [self.core_column_ok(c)] if not k]
            return "; ".join(owed) or None
        owed = getattr(self, "box_step_owed_" + step.replace("-", "_"), None)
        return owed() if owed else None

    def box_needs(self):
        """{vendor: [step: why]} of the selected box steps with work to do on a box."""
        needs = {}
        selected = self.selected_steps()
        for step, vendor in BOX_CONSUMERS.items():
            if step in selected:
                why = self.box_step_owed(step)
                if why:
                    needs.setdefault(vendor, []).append(f"{step}: {why[:160]}")
        return needs

    def held_boxes(self):
        """{vendor: record} of the boxes this release holds (not taken down, not released, not lost)."""
        return {v: b for v, b in (self.state.get("boxes") or {}).items()
                if not b.get("down") and not b.get("released") and not b.get("lost")}

    def box_alive(self, vendor, rec):
        if vendor == "nvidia":
            return bool(rec.get("pod")) and (self.nvc_state_root() / rec["pod"] / "state.env").is_file()
        ref = self.amd_live_ref(rec.get("provider") or "do")
        return ref is not None and ref == rec.get("droplet")

    def boxes_pending(self):
        """The vendors with a selected box step still to run (the schedule's view when one runs)."""
        status = getattr(self, "_status", None)
        out = set()
        for step, vendor in BOX_CONSUMERS.items():
            if step not in self.selected_steps():
                continue
            if status is not None:
                if status.get(step) in ("pending", "running"):
                    out.add(vendor)
            elif not self.recorded(step):
                out.add(vendor)
        # a box still running the measurement smoke after its gate step's verdict (the background fetch lives)
        out |= self.smoke_pending_vendors()
        return out

    def box_plan(self, needs):
        """What gate-boxes rents (or adopts) and for how long, one line per box."""
        c12 = self.commit[:12]
        lines = []
        if "nvidia" in needs:
            live = self.nvc_live()
            what = (f"adopt the live shared NVIDIA pod {live[0]} (nothing rented)" if live else
                    f"rent the shared NVIDIA pod: bash {self.nvc()} up 1 (one pod, 1x sm_89 GPU: RTX 4090, L40S, "
                    "RTX 6000 Ada or L4, out of stock retried by nvidia_central.sh; it deletes itself 60 idle "
                    "minutes after its last job)")
            lines.append(f"would {what}, sync lane {self.BOX_LANE} to {c12}, and hold it busy (nvidia_central.sh "
                         f"sh {self.BOX_LANE}, at most {self.HOLD_MAX_S // 60} minutes a hold, renewed) while "
                         + ", ".join(n.split(':')[0] for n in needs['nvidia']) + " are pending")
        if "amd" in needs:
            live, ref = self.amd_live()
            rents = {"do": f"bash {self.do_amd()} up {self.AMD_LEASE_MIN} (gpu-mi300x1-192gb, else gpu-mi325x1-256gb; "
                           "gfx942)",
                     "hotaisle": f"bash {self.ha_amd()} up {self.AMD_LEASE_MIN} (a Hot Aisle 1x MI300X VM, gfx942; "
                                 "billed from the create, the offering's minimum reservation at least)"}
            what = (f"adopt the live AMD box {ref} ({live}; nothing rented; its lease extended to "
                    f"{self.AMD_LEASE_MIN} minutes)" if live else
                    "rent the AMD box: " + ", else ".join(rents[p] for p in self.amd_box_providers())
                    + f" for a {self.AMD_LEASE_MIN}-minute lease")
            lines.append(f"would {what}, renewed by {self.AMD_RENEW_MIN} minutes every {self.AMD_RENEW_EVERY_S // 60} "
                         "minutes while " + ", ".join(n.split(':')[0] for n in needs['amd']) + " are pending")
        lines.append("then boxes-down takes down what this release rented once every box step has settled")
        return lines

    #: the paper's NVIDIA device (tools/runpod_nvidia_sm89.env NVIDIA_MEASURE_GPUS)
    NVC_MEASURE_GPU = "NVIDIA L40S"

    def nvc_up_env(self, environ=None):
        """The env for `nvidia_central.sh up`: the GPU list passed through explicitly, one GPU per pod.

        2026-11-13: the gate passed only MOJOLEARN_ORCHESTRATOR, so an inherited MOJOLEARN_NVC_GPUS /
        MOJOLEARN_DEVPOD_GPUS reached the script unchecked. Anything but the L40S is refused here unless
        PC_ALLOW_HW_DIFF=1 (then the rows are flagged HW-DIFF); NVC_GPU_COUNTS is always 1.
        """
        environ = os.environ if environ is None else environ
        gpus = environ.get("MOJOLEARN_NVC_GPUS") or environ.get("MOJOLEARN_DEVPOD_GPUS") or self.NVC_MEASURE_GPU
        allow = environ.get("PC_ALLOW_HW_DIFF") == "1"
        if gpus != self.NVC_MEASURE_GPU and not allow:
            raise StepFailed(f"GPU list {gpus!r} refused: the measurement pod is an {self.NVC_MEASURE_GPU} only "
                             "(PC_ALLOW_HW_DIFF=1 to rent another)")
        env = dict(MOJOLEARN_ORCHESTRATOR="1", MOJOLEARN_NVC_GPUS=gpus, MOJOLEARN_DEVPOD_GPUS=gpus,
                   NVC_GPU_COUNTS="1")
        if allow:
            env["PC_ALLOW_HW_DIFF"] = "1"
        return env

    def nvidia_box_up(self):
        boxes = self.state.setdefault("boxes", {})
        prev = boxes.get("nvidia") or {}
        logs = self.rel / "boxes"
        orch = dict(MOJOLEARN_ORCHESTRATOR="1")
        if prev and not prev.get("down") and not prev.get("released") and not prev.get("lost") \
                and self.box_alive("nvidia", prev):
            rec = prev
        elif self.nvc_live():
            # a shared pod is already up (another release run's or a lane's): adopted, nothing rented
            rec = dict(pod=self.nvc_live()[0], rented=False, adopted=True, at=now(), lane=self.BOX_LANE)
            with self._lock:
                boxes["nvidia"] = rec
                self.save()
        else:
            before = self.nvc_live()
            self.must(["bash", self.nvc(), "up", "1"], env=self.nvc_up_env(), log=logs / "nvidia-up.log",
                      what="nvidia_central.sh up 1")
            after = self.nvc_live()
            if not after:
                raise StepFailed(f"nvidia_central.sh up 1 left no shared pod up ({logs / 'nvidia-up.log'})")
            new = [k for k in after if k not in before]
            rec = dict(pod=(new or after)[0], rented=bool(new), adopted=not new, at=now(), lane=self.BOX_LANE)
            with self._lock:
                boxes["nvidia"] = rec
                self.save()
        # the hold and the box jobs run in the gate lane's tree: the lane needs a pod and the frozen source
        self.must(["bash", self.nvc(), "sync", self.BOX_LANE, str(self.source_checkout())],
                  log=logs / "nvidia-sync.log", what=f"nvidia_central.sh sync {self.BOX_LANE}")
        return f"NVIDIA {rec['pod']} " + ("rented" if rec.get("rented") else "adopted (already up)")

    def amd_box_up(self):
        """The AMD box: a live one adopted (its lease extended), else rented from the first provider of
        amd_box_providers() that gives one (DigitalOcean, then Hot Aisle; each `up` checks its own stock and creates
        nothing when it has none). All refusing: StepFailed naming each, and gate-boxes records amd as owed."""
        boxes = self.state.setdefault("boxes", {})
        prev = boxes.get("amd") or {}
        logs = self.rel / "boxes"
        provider, ref = self.amd_live()
        if provider:
            # already up: this release's own box, or adopted; its lease is extended to the first lease
            script = self.amd_script(provider)
            ours = bool(prev.get("rented") and not prev.get("down") and prev.get("droplet") == ref
                        and (prev.get("provider") or "do") == provider)
            self.must(["bash", script, "extend", str(self.AMD_LEASE_MIN)], env=self.amd_env(provider),
                      log=logs / "amd-extend.log", what=f"{Path(script).name} extend")
            rec = dict(droplet=ref, provider=provider, rented=ours, adopted=not ours,
                       at=prev.get("at") if ours else now())
        else:
            rec, refused = None, []
            for provider in self.amd_box_providers():
                script = self.amd_script(provider)
                log = logs / ("amd-up.log" if provider == "do" else f"amd-up-{provider}.log")
                try:
                    self.must(["bash", script, "up", str(self.AMD_LEASE_MIN)], env=self.amd_env(provider), log=log,
                              what=f"{Path(script).name} up {self.AMD_LEASE_MIN}")
                except StepFailed as error:
                    refused.append(f"{provider}: {error}")
                    continue
                ref = self.amd_live_ref(provider)
                if not ref:
                    refused.append(f"{provider}: {Path(script).name} up left no box state ({log})")
                    continue
                rec = dict(droplet=ref, provider=provider, rented=True, adopted=False, at=now())
                break
            if rec is None:
                raise StepFailed("no AMD box from " + " or ".join(self.amd_box_providers()) + ": " + "; ".join(refused))
        rec["lease_extended_at"] = self.clock()
        with self._lock:
            boxes["amd"] = rec
            self.save()
        return (f"AMD {'droplet' if rec['provider'] == 'do' else 'Hot Aisle VM'} {rec['droplet']} "
                + ("rented" if rec["rented"] else "adopted (already up)"))

    def step_gate_boxes(self):
        """GATE-BOXES (ORCHESTRATOR ONLY): the boxes the selected box steps need, up and recorded; held while
        they are pending (BoxKeeper). Never an Apple machine: only the NVIDIA pod and the AMD droplet."""
        needs = self.box_needs()
        if not needs:
            return "not needed: no selected box step has work to do on a box"
        planned = self.saved_plan()
        if planned and (planned.get("boxes") or {}).get("action") == "none":
            # THE PLAN OWES NO DEVICE WORK (tools/release_plan.py): rent nothing. A box step that still
            # reports work points at evidence to restore or a stale plan, never at a rental.
            raise StepFailed("the release plan (" + str(self.plan_json_path()) + ") owes no device work, yet "
                             + "; ".join(n for v in sorted(needs) for n in needs[v])
                             + ": restore the evidence it names or rerun --plan; gate-boxes rents nothing")
        for line in self.box_plan(needs):
            self.say("  " + line)
        # BEFORE THE BILL (post-ledger-once): every input the box steps read is there, so they only submit
        missing = self.ready_to_rent(needs)
        if self.dry:
            for line in missing:
                self.say("  a real run refuses to rent: " + line)
            if not self.orchestrator():
                self.say("  a real run refuses this step without MOJOLEARN_ORCHESTRATOR=1 (only the orchestrator rents)")
            return "would bring up: " + ", ".join(sorted(needs))
        if not self.orchestrator():
            raise StepFailed("gate-boxes rents or holds the " + " and ".join(sorted(needs)) + " box(es) for "
                             + "; ".join(n for v in sorted(needs) for n in needs[v])
                             + ": ORCHESTRATOR ONLY, rerun with MOJOLEARN_ORCHESTRATOR=1")
        if missing:
            raise StepFailed("gate-boxes rents nothing: the box steps would wait on this machine for "
                             + "; ".join(missing))
        # ONE VENDOR'S MISSING BOX STOPS ONLY THAT VENDOR (AGENTS.md part 4, Andrew 2026-12-01): a rental that fails
        # (no stock after the wrapper's own retries) is written to the state as owed (`box_owed`); its gate step
        # stops alone with "owed: <vendor>", every other box step goes on, and a rerun rents only what is owed
        done, owed = [], {}
        for vendor, up in (("nvidia", self.nvidia_box_up), ("amd", self.amd_box_up)):
            if vendor not in needs:
                continue
            try:
                done.append(up())
            except StepFailed as error:
                owed[vendor] = str(error)
        with self._lock:
            box_owed = {v: r for v, r in (self.state.get("box_owed") or {}).items() if v not in needs}
            box_owed.update({v: dict(why=why, at=now()) for v, why in owed.items()})
            if box_owed:
                self.state["box_owed"] = box_owed
            else:
                self.state.pop("box_owed", None)
            self.save()
        self.keep_boxes()
        done += ["OWED %s: no box (%s): gate-%s stops alone" % (v, why[:300], v) for v, why in sorted(owed.items())]
        return "; ".join(done), dict(boxes={v: dict(b) for v, b in self.held_boxes().items()})

    def ready_to_rent(self, needs):
        """Every input the box steps of NEEDS read, there before anything is rented (release_box_watch):
        the reuse plan of this freeze, each vendor's packed candidate wheels and its payload (the frozen source tree the box job syncs). A line
        per missing input; [] when the boxes may be rented. A box step only submits its jobs."""
        def plan():
            # the reuse plan (step reuse-plan) the gate's priors and the legs it ships are read from
            return None if self.dry or Path(self.plan_path).is_file() else f"no reuse plan at {self.plan_path}"

        def wheels(vendor):
            absent = [str(w) for w in self.candidate_gate_wheels(vendor) if not Path(w).is_file()]
            return ("absent " + ", ".join(absent)) if absent and not self.dry else None

        def payload(vendor):
            tree = self.source_checkout(create=not self.dry)
            if not self.dry and not (Path(tree) / "tools" / "ops" / "release_gate.py").is_file():
                return f"the frozen source {tree} has no tools/ops/release_gate.py"
            return None
        return release_box_watch.ready_to_rent(needs, wheels=wheels, payload=payload, plan=plan)

    # the idle-box watchdog: a held box with no box job running is money spent on nothing
    @contextlib.contextmanager
    def box_job(self, vendor):
        """While a box job of VENDOR runs (the gate job; its smoke after the verdict: smoke_pending_vendors): the
        watchdog counts it busy."""
        lock = self.__dict__.setdefault("_box_lock", threading.Lock())
        with lock:
            busy = self.__dict__.setdefault("_box_busy", {})
            busy[vendor] = busy.get(vendor, 0) + 1
        try:
            yield
        finally:
            with lock:
                busy[vendor] -= 1

    def box_rate(self, vendor):
        held = self.held_boxes().get(vendor) or {}
        env = (self.nvc_state_root() / held["pod"] / "state.env" if vendor == "nvidia" and held.get("pod")
               else self.amd_state_env(held.get("provider") or "do") if vendor == "amd" else None)
        return release_box_watch.hourly_rate(vendor, env)

    def idle_watch(self):
        watch = getattr(self, "_idle_watch", None)
        if watch is None:
            with self._lock:
                watch = self.__dict__.setdefault("_idle_watch", release_box_watch.IdleBoxWatch(
                    say=self.say, clock=self.clock, rate=self.box_rate, state=self.state, save=self.save))
        return watch

    def watch_idle_boxes(self):
        """One watchdog pass (the box keeper's tick): IDLE BOX lines and the state's idle totals."""
        with self.__dict__.setdefault("_box_lock", threading.Lock()):
            busy = {v for v, n in (getattr(self, "_box_busy", None) or {}).items() if n > 0}
        busy |= self.smoke_pending_vendors()   # the gate job still runs its measurement smoke
        return self.idle_watch().tick(self.held_boxes(), busy)

    def have_gate_boxes(self, rec):
        needs = self.box_needs()
        if not needs:
            return "not needed: no selected box step has work to do on a box"
        held = self.held_boxes()
        if all(v in held and self.box_alive(v, held[v]) for v in needs):
            return "have " + ", ".join(f"{v} {held[v].get('pod') or held[v].get('droplet')}" for v in sorted(needs))
        return None

    # the keeper: a thread of the release process, never a background service; it ends with the run
    def keep_boxes(self):
        """Start the BoxKeeper unless it runs, when this release holds a box (a real run only)."""
        if self.dry or self.readonly or not self.held_boxes():
            return None
        with self._lock:
            keeper = getattr(self, "_keeper", None)
            if keeper is None or not keeper.alive():
                keeper = self._keeper = BoxKeeper(self)
                keeper.start()
        return keeper

    def stop_keeper(self):
        keeper = getattr(self, "_keeper", None)
        if keeper is not None:
            keeper.stop()

    BOX_TAG_RE = re.compile(r"box_persist: job (\S+) persists to R2|persisted as (\S+)|resuming (\S+) \(launched")

    def box_job_tags(self):
        """The R2 tags of every box job this freeze launched (the gate and producer logs name them)."""
        tags = []
        for log in sorted(self.rel.glob("gates/*.log")) + sorted(self.rel.glob("published/*.log")):
            try:
                text = log.read_text(errors="replace")
            except OSError:
                continue
            for m in self.BOX_TAG_RE.finditer(text):
                tag = next(g for g in m.groups() if g).rstrip(".,;)")
                if tag not in tags:
                    tags.append(tag)
        return tags

    def box_job_home(self, tag):
        return any((d / "final").is_dir() for d in (self.rel / "gates" / f"fetch-{tag}",
                                                    self.rel / "published" / f"fetch-{tag}",
                                                    self.rel / "box-fetch" / tag))

    def step_boxes_down(self):
        """BOXES-DOWN: every box job's results home first (tools/box_persist.py fetch --tag), then what
        gate-boxes rented taken down; an adopted box is released, never taken down."""
        held = self.held_boxes()
        # NEVER WHILE A BOX RUNS THE MEASUREMENT SMOKE (2026-11-08): it runs last in the gate job, after the gate
        # step's verdict; its final results come home first (the keeper holds the box meanwhile)
        if held:
            self.settle_measure_smoke("boxes-down")
        self.stop_keeper()
        if not held:
            return "nothing to take down: this release holds no box"
        tags = self.box_job_tags()
        missing = [t for t in tags if not self.box_job_home(t)]
        failed = []
        for tag in missing:
            rc = self.run([PY, self.box_persist(), "fetch", "--tag", tag, "--dest", self.rel / "box-fetch" / tag,
                           "--extract"], log=self.rel / "boxes" / f"fetch-{tag}.log")
            if rc != 0 and not self.dry:
                failed.append(tag)
        if failed:
            raise StepFailed("the results of " + ", ".join(failed) + " are not home; nothing is taken down (the pod "
                             "deletes itself idle, the droplet at its lease); rerun boxes-down")
        rented = {v: b for v, b in held.items() if b.get("rented")}
        if self.dry:
            for v, b in sorted(held.items()):
                self.say(f"  would {'take down' if v in rented else 'release (adopted, left up)'} {v} "
                         f"{b.get('pod') or b.get('droplet')}")
            return f"would pull {len(missing)} job result(s) home and take down {', '.join(sorted(rented)) or 'nothing'}"
        if rented and not self.orchestrator():
            raise StepFailed("boxes-down deletes rented boxes: ORCHESTRATOR ONLY, rerun with MOJOLEARN_ORCHESTRATOR=1")
        done = []
        for vendor, rec in sorted(held.items()):
            if vendor in rented:
                if vendor == "nvidia":
                    self.must(["bash", self.nvc(), "down", rec["pod"]], env=dict(MOJOLEARN_ORCHESTRATOR="1"),
                              log=self.rel / "boxes" / "nvidia-down.log", what="nvidia_central.sh down")
                else:
                    provider = rec.get("provider") or "do"
                    self.must(["bash", self.amd_script(provider), "down"], env=self.amd_env(provider),
                              log=self.rel / "boxes" / "amd-down.log",
                              what=f"{Path(self.amd_script(provider)).name} down")
            with self._lock:
                rec["down" if vendor in rented else "released"] = now()
                self.save()
            done.append(f"{vendor} {rec.get('pod') or rec.get('droplet')} "
                        + ("taken down" if vendor in rented else "released (adopted, left up)"))
        return f"{len(tags)} box job(s) home ({len(missing)} fetched now); " + "; ".join(done)

    def have_boxes_down(self, rec):
        return None if self.held_boxes() else "have: this release holds no box"

    def step_native_checks(self):
        """THE FULL NATIVE CHECKS (Andrew, 2026-12-04; tools/release_native_checks.py): native-checks.yml suite=checks
        (the CPU column) for this commit on the free GitHub runners, dispatched at the start beside the Linux legs
        (or a run of the same commit reused: the one recorded in the state, else a finished or running one on
        GitHub), waited for, its SUMMARY.md downloaded to <rel>/native-checks/. A release REFUSES on any failing or
        missing check (every publish needs this step); a measurement build reports "native checks P/N" with the
        failing names and never refuses, even when no summary could be had."""
        measurement = bool(getattr(self.args, "candidate_version", ""))
        c12 = self.commit[:12]
        if self.dry:
            return (f"would dispatch (or reuse a run of {c12}) gh workflow run {release_native_checks.WORKFLOW} --ref "
                    f"{release_native_checks.WORKFLOW_REF} -f ref={self.commit} -f suite=checks -f column=cpu, wait "
                    "beside the legs and judge its SUMMARY.md" + ("" if measurement else " (any failure refuses publish)"))
        redo = set((getattr(self.args, "redo", "") or "").split(","))

        def on_run(rec):
            with self._lock:
                self.state["native_checks"] = dict(rec, at=now())
                self.save()

        try:
            res = release_native_checks.run(self.commit, self.rel / "native-checks", say=self.say,
                                            recorded=self.state.get("native_checks"),
                                            reuse=NATIVE_CHECKS_STEP not in redo, on_run=on_run)
        except (RuntimeError, ValueError, OSError) as exc:
            if measurement:
                return (f"native checks: NO SUMMARY ({str(exc)[:300]}); reported, a measurement build does not "
                        "refuse", dict(native_checks=dict(self.state.get("native_checks") or {}, error=str(exc))))
            raise StepFailed(f"native checks: no summary ({exc}); a release publishes only on a full native-checks "
                             "pass")
        with self._lock:
            self.state["native_checks"] = dict(res, at=now())
            self.save()
        line = f"{release_native_checks.verdict_line(res)} ({res.get('url')})"
        if not release_native_checks.ok(res) and not measurement:
            raise StepFailed(line + f"; SUMMARY {res.get('summary')}: a release refuses to publish on any failing "
                             "native check (fix them, freeze again)")
        return line, dict(native_checks=res)

    def step_native_checks_gpu(self):
        """The GPU column of the native checks (tools/ops/native_checks_gpu_job.sh, NVIDIA only: the script has no
        ROCm path) as OWED evidence on the pod gate-boxes holds: one persisted job in the gate lane's tree (synced
        to the frozen source by gate-boxes), submitted, never waited for, gating nothing. Read it with
        `tools/box_persist.py fetch --tag <tag>` and `tools/ops/native_checks_report.py report <dir>`."""
        held = self.held_boxes().get("nvidia")
        if not held and not self.dry:
            return ("owed: no NVIDIA pod held (gate-boxes did not run or found none): submit "
                    f"{release_native_checks.GPU_JOB} with NC_EXPECT_COMMIT={self.commit} on the next held pod")
        cmd = release_native_checks.gpu_submit_argv(self.nvc(), self.BOX_LANE, self.commit)
        log = self.rel / "boxes" / "native-checks-gpu-submit.log"
        if not self.dry:
            log.parent.mkdir(parents=True, exist_ok=True)
        self.must(cmd, log=log, what="nvidia_central.sh submit (the GPU native checks)")
        if self.dry:
            return "would submit the GPU native checks to the held NVIDIA pod (owed evidence, gates nothing)"
        job = release_native_checks.parse_gpu_submit(log.read_text(errors="replace") if log.is_file() else "")
        fetch = f"python3 tools/box_persist.py fetch --tag {job['tag']}" if job.get("tag") else f"see {log}"
        return (f"owed: GPU native checks submitted as {job.get('job') or '?'} on {held.get('pod')}; read: {fetch}, "
                "then python3 tools/ops/native_checks_report.py report <dir>",
                dict(native_checks_gpu=dict(job, commit=self.commit, pod=held.get("pod"), log=str(log))))

    def step_record(self):
        if self.args.publish != "pypi":
            return "skipped (not published to PyPI)"
        published = self.published_platforms()
        if not published:
            return "nothing published yet", dict(platforms=[])
        # the measurement smoke's summaries home and recorded (SOFT) first: the evidence set carries them
        self.settle_measure_smoke("record")
        # THE RELEASE GATE cannot be skipped: every published Linux vendor needs its gate PASS
        # (or the owner's --owner-waiver), and every pre- and post-publication row (release_gate)
        if not self.dry:
            ready, reasons = self.publication_gate(vendors=[v for v in GATE_VENDORS if v in published])
            if not ready:
                raise StepFailed("release record requires the candidate gates and "
                                 + ("identity-admit's admission: " if self.single()
                                    else "the pre- and post-publication ledger checks: ") + "; ".join(reasons))
        # THE RELEASE EVIDENCE SET (Andrew 2026-11-06; tools/release_evidence_set.py): ONE committed set at the
        # fixed bench/results/release_evidence/, replaced as a whole by every release, the release tag v<version>
        # on the commit that holds it; no dated directory per release. The record files the next release's
        # reuse plan reads (alpha manifests, admissions, provenance, binding identities, the PTX proof) are
        # staged here first and enter the set under the same names.
        import release_evidence_set
        tag = release_evidence_set.TAG_FORMAT.format(version=self.version)
        fixed = ROOT / release_evidence_set.EVIDENCE_DIR
        if self.dry:
            return "would replace %s with the %s evidence and tag %s" % (
                fixed.relative_to(ROOT), self.version, tag), dict(platforms=published)
        local_tag = git("rev-parse", "-q", "--verify", f"refs/tags/{tag}^{{commit}}", check=False)
        remote_tag = git("ls-remote", "--tags", "origin", f"refs/tags/{tag}", check=False)
        if local_tag or remote_tag.strip():
            raise StepFailed(f"the release tag {tag} already exists; a release tag is never moved")
        stage = self.stage_record_files(published)
        try:
            manifest = release_evidence_set.write_set(self.evidence_set_context(published, stage), ROOT)
        except release_evidence_set.EvidenceError as exc:
            raise StepFailed(str(exc))
        self.say(f"  wrote {fixed.relative_to(ROOT)}: {len(manifest['items'])} items, "
                 f"{len(manifest['absent_optional'])} optional absent, {len(manifest['references'])} references")
        # `git add -A` on the directory stages the previous set's removed files too: only this set remains
        self.must(["git", "-C", ROOT, "add", "-A", "--", fixed], what="git add record")
        self.must(["git", "-C", ROOT, "commit", "-q", "-m",
                   f"Release evidence for {self.version} ({', '.join(published)}): replaces the previous set",
                   "-m", "Co-Authored-By: Claude Opus 5.5 (1M context) <noreply@anthropic.com>"],
                  what="git commit record")
        branch = git("rev-parse", "--abbrev-ref", "HEAD")
        # main has usually moved on during the builds; the record rides on top
        # of it (0.8.16's record push was rejected as non-fast-forward)
        self.must(["git", "-C", ROOT, "fetch", "-q", "origin", branch], what="git fetch")
        self.must(["git", "-C", ROOT, "rebase", "-q", f"origin/{branch}"], what="git rebase record onto origin")
        self.must(["git", "-C", ROOT, "push", "origin", f"HEAD:refs/heads/{branch}"], what="git push record")
        # THE RELEASE TAG on the commit that holds this set: `git show v<version>:<set>/manifest.json`
        self.must(["git", "-C", ROOT, "tag", "-a", tag, "-m", f"mojolearn {self.version}: release evidence", "HEAD"],
                  what="git tag release")
        self.must(["git", "-C", ROOT, "push", "origin", f"refs/tags/{tag}"], what="git push release tag")
        return str(fixed.relative_to(ROOT)) + f" ({', '.join(published)}) committed on {branch}, tagged {tag}", \
            dict(platforms=published)

    def stage_record_files(self, published):
        """The record files of this release, written fresh into <commit12>/record-staged/ (cleared first)."""
        rec = self.rel / "record-staged"
        if rec.exists():
            shutil.rmtree(rec)
        rec.mkdir(parents=True)
        for platform in published:
            art = self.rel / f"publish-{platform}"
            smoke = (self.recorded(self.publish_step(platform)) or {}).get("smoke") \
                or self.rel / f"smoke-{platform}" / "results.json"
            for src, name in ((art / "artifact" / "alpha-manifest.json", f"alpha-manifest-{platform}.json"),
                              (art / "file-admission.json", f"file-admission-{platform}.json"),
                              (Path(smoke), f"{'light-smoke' if self.gpu_smoke() else 'self-test'}-{platform}.json")):
                if src.is_file():
                    shutil.copy2(src, rec / name)
        write_json(rec / "release-provenance.json", self.release_provenance())
        # The identity of every shipped binding and what it shipped as, so the
        # next release decides REUSE or BUILD from this record alone (the
        # Apple toolchain that built the macOS wheel included).
        linux = [self.split_final(k) for k in SPLIT_PACKAGES if k in published]
        release_reuse.record_identities(self.plan(), linux, self.macos_wheel() if "macos" in published else None,
                                        rec / "binding-identities.json")
        # THE PTX SET'S ORIGINAL PROOF (lane ptx-reuse, 2026-11-01): the build
        # proof, PTX_BASELINE.json and stage manifest of the leg whose PTX bytes
        # shipped, so the next release can take the published PTX set from this
        # record alone (release_reuse.ptx_proof_source) when no PTX binding builds.
        if "nvidia" in published:  # the PTX set ships in mojolearn-nvidia (2026-11-05)
            leg = self.shipped_ptx_leg()
            if leg:
                try:
                    self.say("  retained the PTX proof: " + str(release_reuse.record_ptx_proof(rec, **leg)))
                except (OSError, ValueError, KeyError, SystemExit) as exc:
                    self.say(f"  NOTE the PTX proof is not retained ({exc}); the next release builds its PTX set")
            else:
                self.say("  NOTE no PTX leg named for the shipped PTX set; the next release builds its PTX set")
        return rec

    def evidence_set_context(self, published, stage):
        """tools/release_evidence_set.py's view of this release (paths, state, wheels; nothing is run)."""
        import release_evidence_set
        date = changelog_date(ROOT, self.version, text=file_at(self.commit, "CHANGELOG.md") or "") \
            or dt.date.today().isoformat()
        single = bool(self.single())
        gate_dirs = {}
        for vendor in GATE_VENDORS:
            if vendor in published:
                try:
                    gate_dirs[vendor] = self.gate_out(vendor)
                except (StepFailed, OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
                    self.say(f"  NOTE no gate directory for {vendor}: {exc}")
        admitted = self.state.get("identity_admitted")
        # the core verify's references the frozen source carries (compiled into every library of the release); until
        # d644b934fd the old package's admitted table (bindings/mojolearn/verify_reference/table.json)
        table, table_ref = None, ""
        path = CORE_REFERENCE_FILES[0]
        text = file_at(self.commit, path)
        if text:
            table = stage.parent / "record-references.json"
            table.write_text(text)
            table_ref = "%s:%s" % (self.commit, path)
        wheels = {platform: wheel for platform, wheel, _ in self.platform_wheels() if wheel}
        git_version = subprocess.run(["git", "--version"], capture_output=True, text=True).stdout.strip()
        return release_evidence_set.Context(
            version=self.version, commit=self.commit, tooling_commit=self.tooling_commit, date=date, rel=self.rel,
            staged=stage, publish=self.args.publish, published=list(published), wheels=wheels, single=single,
            gate_dirs=gate_dirs, steps=dict(self.state.get("steps") or {}), identity_admitted=admitted,
            adapters=os.environ.get("MOJOLEARN_RELEASE_ADAPTERS", "1") != "0", table=table, table_ref=table_ref,
            box_tags=self.box_job_tags(),
            tools=dict(git=git_version, release_py_sha256=sha256(Path(__file__)), tooling_commit=self.tooling_commit))

    def publish_step(self, platform):
        """The publish step of the pipeline whose platform is `platform`."""
        return next(p["publish"] for p in self.PIPELINES.values() if p["platform"] == platform)

    def platform_wheels(self):
        """[(platform, wheel, smoke receipt)] of every wheel this release publishes."""
        rows = []
        for platform in SPLIT_PACKAGES:
            # the Linux mojolearn has no receipt (no smoke installs it): none, not NVIDIA's
            smoke = (self.recorded(self.publish_step(platform)) or {}).get("smoke") or (
                self.rel / ("column-amd" if platform == "amd" else "smoke-linux") / "results.json"
                if platform != "linux-meta" else self.rel / "no-smoke-linux-meta.json")
            rows.append((platform, self.split_final(platform), Path(smoke)))
        return rows + [("macos", self.macos_wheel(), self.rel / "smoke-macos" / "results.json" if self.gpu_smoke()
                        else self.macos_self_test())]

    # ------------------------------------------------------------ the run
    # ------------------------------------------------------------ done steps short-circuit
    # DONE STEPS SHORT-CIRCUIT (lane release-no-hands, 2026-11-04). A step recorded done at this
    # commit whose output still checks out returns its "have ..." result BEFORE its method runs, so no
    # refusal or recomputation at the top of a step can stop a resumed release (0.8.65: the publish
    # run re-executed a done linux-assemble, hit the refusal at the top of the method, and `--only`
    # juggling was the workaround). run_step asks have_<step>(rec): a string means "have it", None or a
    # raised error means "run the step", whose own checks then decide. A step with no have_<step> and
    # not in SKIP_IF_RECORDED (the freeze steps, which check the frozen source) runs as before.
    HAVE_ERRORS = (StepFailed, OSError, ValueError, KeyError, TypeError, AttributeError, zipfile.BadZipFile,
                   subprocess.SubprocessError)

    def have(self, step, rec):
        """The "have ..." result of STEP recorded done (REC) at this commit, or None to run it."""
        check = getattr(self, "have_" + step.replace("-", "_"), None)
        if rec is None or check is None:
            return None
        try:
            got = check(rec)
        except self.HAVE_ERRORS:
            return None
        return str(got) if got else None

    def linux_packed(self):
        """Every final split wheel of this commit is there (linux-pack's output)."""
        finals = self.split_finals()
        return bool(finals) and all(finals.values()) and wheel_commit(finals["linux"]) == self.commit

    def have_reuse_plan(self, rec):
        doc = read_json(self.plan_path)
        if (doc and doc.get("schema") == release_reuse.PLAN_SCHEMA and doc.get("commit") == self.commit
                and release_reuse.record_modes(doc) == self.release_modes
                and (doc.get("builders_override") or {}) == self.builders_override()):
            return "have " + str(self.plan_path)
        return None

    def have_linux_builds(self, rec):
        if self.linux_packed():
            return "have the packed Linux wheels of this commit (the legs' output is packed)"
        if self.recorded("linux-wait") and self.have_linux_wait(self.recorded("linux-wait")):
            return "have every leg built and verified (linux-wait done " + self.recorded("linux-wait")["at"] + ")"
        return None

    def have_linux_wait(self, rec):
        if self.linux_packed():
            return "have the packed Linux wheels of this commit (the legs' output is packed)"
        self.host_composition()  # a changed composition receipt raises: the step itself decides
        legs = [l for l in linux_legs(self) if not self.admitted_leg(l.name)]
        if all(l.done(self.commit) for l in legs):
            return "have every leg done at this commit: " + (", ".join(l.name for l in legs) or "none to build")
        return None

    def have_linux_assemble(self, rec):
        if self.linux_packed():
            return "have the packed Linux wheels of this commit (the assembled sets are packed)"
        if not self.assembly_needed():
            return "not needed: every Linux binding is built by the legs"
        return ("have " + str(self.assembled_marker().parent)) if self.assembled_ok() else None

    def have_linux_pack(self, rec):
        return ("have " + ", ".join(w.name for w in self.split_finals().values())) if self.linux_packed() else None

    def have_macos_build(self, rec):
        w = self.macos_wheel()
        return ("have " + w.name) if w and wheel_commit(w) == self.commit else None

    def have_macos_smoke(self, rec):
        return self.step_macos_smoke()   # runs nothing (the Apple column is the core verify in gate-apple)

    def have_gate_apple(self, rec):
        core, core_why = self.core_column_ok("apple")
        if not core:
            return None
        if not adapter_gate_module().enabled():
            return core_why + "; adapters skipped (MOJOLEARN_RELEASE_ADAPTERS=0: the adapter smoke is off)"
        ok, why = self.apple_adapters_ok()
        return (core_why + "; " + why + " (receipt exists)") if ok else None

    def have_column(self, name):
        if not self.gpu_smoke():
            return self.NO_GPU_SKIP
        ok = next(ok for n, _, ok, _ in self.column_specs() if n == name)
        return f"have the {name} column PASSED for this wheel" if ok() else None

    def have_gpu_column_nvidia(self, rec):
        return self.have_column("nvidia")

    def have_gpu_column_nvidia_hopper(self, rec):
        return self.have_column("nvidia-hopper") if self.hopper_required() or not self.gpu_smoke() else rec.get("result")

    def have_gpu_column_amd(self, rec):
        return self.have_column("amd")

    def have_gate_vendor(self, vendor):
        """The gate job's PASS and every core verify column of the vendor admissible, or None."""
        ok, why = self.gate_ok(vendor)
        cols = [self.core_column_ok(c) for c in self.vendor_columns(vendor)]
        if not ok or not all(k for k, _ in cols):
            return None
        return "; ".join([why] + [w for _, w in cols])

    def have_gate_nvidia(self, rec):
        return self.have_gate_vendor("nvidia")

    def have_gate_amd(self, rec):
        return self.have_gate_vendor("amd")

    def run_step(self, step):
        """Run one step; 'done', 'failed' or 'held'. Never raises in a real run:
        a crash is a failed step, reported, so the other pipeline goes on."""
        rec = self.recorded(step)
        if rec and self.skip_recorded(step, rec):
            self.say(f"-- {step}: done {rec['at']} ({rec.get('result', '')})")
            return "done"
        have = self.have(step, rec)
        if have:
            self.say(f"-- {step}: done {rec['at']}: {have}")
            if step == "gate-boxes":
                self.keep_boxes()
            return "done"
        if step in BOX_CONSUMERS:
            self.keep_boxes()   # a later run's box steps keep the boxes an earlier run brought up
        self.say(f"-- {step}")
        shown = self.commands_shown
        started = time.monotonic()   # waste.json: per-step seconds (tools/release_plan.py)
        try:
            out = getattr(self, "step_" + step.replace("-", "_"))()
            result, data = out if isinstance(out, tuple) else (out, {})
            if self.dry and self.commands_shown > shown:
                result = "pending: would run the command(s) above"
        except StepHeld as exc:
            if self.dry:
                self.say(f"   A REAL RUN WOULD STOP HERE: {exc}")
                return "done"
            self.say(f"   HELD at {step}: {exc}")
            self.fail(step, exc, held=True)
            return "held"
        except StepFailed as exc:
            if self.dry:
                self.say(f"   A REAL RUN WOULD STOP HERE: {exc}")
                return "done"
            self.say(f"   STOPPED at {step}: {exc}")
            self.fail(step, exc)
            return "failed"
        except (Exception, SystemExit) as exc:
            if self.dry:
                raise
            self.say(f"   CRASHED at {step}: {exc!r}\n" + traceback.format_exc(limit=6))
            self.fail(step, f"{type(exc).__name__}: {exc}")
            return "failed"
        self.say(f"   {result}")
        if not self.dry:
            data = dict(data)
            data.setdefault("seconds", round(time.monotonic() - started, 1))
            name = "step_" + step.replace("-", "_")
            # only the release's own step (a test that replaces the step on the instance prefetches nothing)
            own = getattr(getattr(self, name), "__func__", None) is getattr(type(self), name, None)
            if (step in self.LEDGER_PREFETCH_AFTER and own and not getattr(self, "readonly", False)
                    and not str(result).startswith("skipped") and ledger_on(self)):
                # before the step reports done, so the gate boxes are rented only after it (LEDGER_PREFETCH_AFTER)
                data["ledger_prefetch"] = self.prefetch_ledger_rounds(step)
            self.mark(step, result=result, **data)
        return "done"

    def schedule(self, selected):
        """THE PIPELINES, AT ONCE. A step starts when every step it needs is
        done (and its resource is free); a failed, held or blocked need blocks
        it, and nothing else. Returns {step: done|failed|held|blocked|skipped}."""
        status = {s: ("pending" if s in selected else "skipped") for s in self.STEPS}
        self._status = status   # the box keeper reads which box steps are still pending
        busy = set()
        events = queue.Queue()

        def worker(step):
            self._tl.tag = self.PIPELINE_OF[step] if self.PIPELINE_OF[step] in self.PIPELINES else ""
            self._tl.step = step   # the ledger evaluation document's computed_by
            try:
                events.put((step, self.run_step(step)))
            except BaseException as exc:  # run_step never raises; this is a last resort
                events.put((step, "failed"))
                self.errors[step] = repr(exc)

        while True:
            changed = True
            while changed:
                changed = False
                for s in self.STEPS:
                    if status[s] != "pending":
                        continue
                    bad = [d for d in self.NEEDS[s] if status[d] in ("failed", "held", "blocked")]
                    if bad:
                        status[s] = "blocked"
                        self.blocked_by[s] = bad[0]
                        changed = True
            for s in self.STEPS:
                if status[s] != "pending":
                    continue
                if any(status[d] not in ("done", "skipped") for d in self.NEEDS[s]):
                    continue
                if any(status[d] in ("pending", "running") for d in self.AFTER.get(s, ())):
                    continue
                res = self.RESOURCE[s]
                if res and res in busy:
                    continue
                status[s] = "running"
                if res:
                    busy.add(res)
                threading.Thread(target=worker, args=(s,), name="release-" + s, daemon=True).start()
            if not any(v == "running" for v in status.values()):
                if any(v == "pending" for v in status.values()):
                    raise RuntimeError("release: a step can never start: " + ", ".join(
                        s for s, v in status.items() if v == "pending"))
                return status
            step, outcome = events.get()
            status[step] = outcome
            busy.discard(self.RESOURCE[step])

    def report(self, status):
        """Both outcomes, one line each, and what a rerun does."""
        self.say("== pipelines")
        for s in self.STEPS:
            if self.PIPELINE_OF[s] == "common" and status[s] in ("failed", "held"):
                self.say(f"   common: {status[s].upper()} at {s}: {self.errors.get(s, '')}")
        lines = []
        for name, p in self.PIPELINES.items():
            steps = [s for s in self.STEPS if self.PIPELINE_OF[s] == name] + \
                [d for s in self.STEPS if self.PIPELINE_OF[s] == name for d in self.NEEDS[s]
                 if self.PIPELINE_OF[d] not in (name, "common")]
            pub = p["publish"]
            if status[pub] == "done" and self.recorded(pub):
                line = f"{name}: PUBLISHED ({self.recorded(pub).get('result', '')})"
            elif status[pub] == "done":
                line = f"{name}: done through {pub}"
            else:
                order = [s for s in self.STEPS if s in steps]
                first = next((s for s in order if status[s] in ("failed", "held")), None)
                blocked = next((s for s in order if status[s] == "blocked"), None)
                if first:
                    line = f"{name}: {status[first].upper()} at {first}: {self.errors.get(first, '')}"
                elif blocked:
                    by = self.blocked_by.get(blocked)
                    line = f"{name}: BLOCKED at {blocked}, which needs {by} ({status.get(by)})"
                else:
                    line = f"{name}: not published ({pub} {status[pub]})"
            lines.append(line)
            self.say("   " + line)
        for s in [s for s in self.STEPS if self.PIPELINE_OF[s] == "finish"]:
            if status[s] in ("done",) and self.recorded(s):
                self.say(f"   {s}: {self.recorded(s).get('result', '')}")
            elif status[s] not in ("skipped",):
                self.say(f"   {s}: {status[s]}" + (f": {self.errors[s]}" if s in self.errors else ""))
        ok = all(v in ("done", "skipped") for v in status.values())
        if not ok:
            self.say(f"   Rerun `pixi run release {self.version}"
                     + (f" --publish {self.args.publish}" if self.args.publish else "")
                     + "`: it resumes only what is not done (`--status` shows what that is).")
        return ok

    def banner(self):
        c = self.state.get("commit")
        head = git_at(ROOT, "rev-parse", "HEAD") or "?"
        self.say(f"   state {self.state_path}; source commit {c or '(not frozen yet: HEAD ' + head[:12] + ')'}")
        if c and head != c:
            self.say(f"   tooling: this checkout {ROOT} at {head[:12]}; the source is read from "
                     f"{self.source_checkout(create=False)}")

    # ------------------------------------------------------------ --plan (tools/release_plan.py)
    #: release step -> (gate kind in the decision table, device it runs on)
    PLAN_STEP_KINDS = {
        "freeze-version": ("metadata", None), "freeze-changelog": ("metadata", None),
        "freeze-docs-facts": ("metadata", None), "freeze-commit": ("metadata", None),
        "reuse-plan": ("metadata", None), "finish-line": ("metadata", None), "record": ("metadata", None),
        "readiness": ("metadata", None),
        "rehearsal": ("package", None), "linux-wait": ("package", None), "linux-assemble": ("package", None),
        "linux-pack": ("package", None),
        "cross-compile": ("artifact", None), "linux-builds": ("artifact", None), "macos-build": ("artifact", None),
        "macos-smoke": ("loading", None),
        "gate-apple": ("numerical", None), "gate-nvidia": ("numerical", "nvidia"), "gate-amd": ("numerical", "amd"),
        "gpu-column-nvidia": ("numerical", "nvidia"), "gpu-column-nvidia-hopper": ("numerical", "nvidia"),
        "gpu-column-amd": ("numerical", "amd"),
        "published": ("package", None), "identity-at-freeze": ("metadata", None),
        "testpypi-rehearsal": ("package", None),
        "identity-cpu": ("numerical", None), "identity-admit": ("package", None),
    }
    #: core verify column -> the box it runs on (the CPU and Apple columns run on this machine: never rented)
    PLAN_COLUMN_DEVICE = {"nvidia": "nvidia", "amd": "amd", "cpu": None, "ptx": "nvidia", "apple": None}

    def plan_json_path(self):
        return Path(getattr(self.args, "plan_json", "") or (self.rel / "plan.json"))

    def saved_plan(self):
        try:
            doc = read_json(self.plan_json_path())
        except AttributeError:   # a partial Release (tests, a publisher called directly): no release dir
            return None
        return doc if doc and doc.get("schema") == release_plan_module().SCHEMA and doc.get("commit") == self.commit \
            else None

    def plan_blocks_publication(self):
        """Rows of this commit's saved plan that still hold publication NOW: an unresolved failure whose step
        is not recorded since, and evidence to restore that is still not on this machine. Owed work is
        enforced by the step graph itself. No saved plan: nothing extra (the ledger gate still applies)."""
        plan = self.saved_plan()
        if not plan:
            return []
        held = []
        restore = {r["id"]: r for r in plan.get("restore") or []}
        for row in (plan.get("publish") or {}).get("blocked") or []:
            if row["reason"].startswith("unresolved failure") and not self.recorded(row["id"]):
                held.append(f"{row['id']}: {row['reason']}")
            elif row["id"] in restore and not Path(restore[row["id"]].get("local_path") or "/nonexistent").exists():
                held.append(f"{row['id']}: {row['reason']}")
        return held

    def plan_lane_facts(self, previous, columns):
        """{column: {lane: facts}} of the core verify: every lane whose reference the frozen source records
        (core/verify_references.json), the same lanes on every column, owed on a column until its core verify is
        admissible for this frozen source (core_column_ok); static, no box. Until d644b934fd the lanes were the old
        harness's, selected by family (family_lanes)."""
        out, notes = {}, []
        text = file_at(self.commit, CORE_REFERENCE_FILES[0])
        try:
            lanes = sorted((json.loads(text) or {}).get("lanes") or {}) if text else []
        except ValueError as exc:
            lanes = []
            notes.append(f"identity: {CORE_REFERENCE_FILES[0]} at {self.commit[:12]} does not read ({exc})")
        if not lanes:
            notes.append(f"identity: no recorded core verify reference at {self.commit[:12]}: identity-cpu holds")
        notes.append("identity: the core verify runs every lane on every column (%d with a reference)" % len(lanes))
        for col in columns:
            if col not in self.PLAN_COLUMN_DEVICE:
                notes.append(f"identity column {col}: unknown (columns: {', '.join(self.PLAN_COLUMN_DEVICE)})")
                continue
            ok, why = self.core_column_ok(col)
            out[col] = {lane: dict(owed=not ok, device=self.PLAN_COLUMN_DEVICE.get(col), reason=why) for lane in lanes}
        return out, notes

    def plan_facts(self):
        rp = release_plan_module()
        prev = (self.plan().get("previous") or {})
        previous = prev.get("source_commit")
        facts = dict(version=self.version, commit=self.commit, previous=previous, notes=[])
        # --plan creates no source checkout (nothing runs): read the history from this tree then (0.9.1 --plan raised
        # CalledProcessError on the missing <version>/source/<commit12>)
        repo = self.src if Path(self.src).is_dir() else ROOT
        facts["changes"] = rp.changed_paths(previous, self.commit, repo=repo) if previous else []
        try:
            facts["groups"] = rp.group_facts(repo, previous, self.commit)
        except Exception as exc:  # the plan says so; a group with no facts is never a hit
            facts["groups"] = {}
            facts["notes"].append(f"compile groups: no closure facts ({type(exc).__name__}: {exc})")
        columns = [c for c in (getattr(self.args, "plan_columns", "") or "").split(",") if c]
        facts["lanes"], notes = self.plan_lane_facts(previous, columns)
        facts["notes"] += notes
        prev_rel = (self.base.parent / str(prev.get("version")) / previous[:12]) if previous and prev.get("version") \
            else None
        gates = {}
        for step in self.selected_steps():
            if step not in self.PLAN_STEP_KINDS:
                continue
            k, device = self.PLAN_STEP_KINDS[step]
            st, detail = self.step_state(step)
            row = dict(kind=k, device=device, state="done" if st == "done" else ("failed" if st in ("failed", "held")
                                                                               else "owed"), reason=detail)
            if st != "done" and step in BOX_CONSUMERS:
                row["self_checked"] = True
                why = self.box_step_owed(step)
                row["reason"] = why or "nothing owed on its box"
                if not why:
                    row.update(state="done", device=None)
            if prev_rel is not None:
                evid = prev_rel / step
                row["previous_evidence"] = dict(local=evid.exists(), local_path=str(evid),
                                                retained=f"release ledger R2 receipts of {prev.get('version')}")
            gates[step] = row
        facts["gates"] = gates
        facts["failures"] = [dict(id=step, reason=f.get("error", ""), resolved=bool(self.recorded(step)))
                             for step, f in (self.state.get("failures") or {}).items()
                             if f.get("commit") == self.state.get("commit")]
        facts["leases"] = {"nvidia": self.HOLD_MAX_S // 60, "amd": self.AMD_LEASE_MIN}
        # the macOS build path, a key field: the previous release's (from its retained bincache keys) and ours
        prev_keys = sorted((prev_rel / "macos-bincache" / "provenance" / "keys").glob("*.json")) if prev_rel else []
        facts["macos_paths"] = dict(this=str(Path(self.src).resolve()),
                                    previous=(read_json(prev_keys[0]) or {}).get("repo_path") if prev_keys else None)
        facts["step_seconds"] = {s: r.get("seconds") for s, r in (self.state.get("steps") or {}).items()
                                 if isinstance(r, dict) and r.get("commit") == self.state.get("commit")
                                 and isinstance(r.get("seconds"), (int, float))}
        facts["previous_waste"] = rp.previous_waste(self.base.parent, self.version)
        return facts

    def release_plan(self):
        """--plan: gather the facts, apply the decision table (tools/release_plan.py), print one line per
        decision, write plan.json and plan-facts.json. Runs, rents and publishes nothing."""
        rp = release_plan_module()
        self.say(f"== mojolearn release {self.version} --plan (nothing runs, nothing is rented)")
        facts = self.plan_facts()
        plan = rp.decide(facts)
        plan["notes"] = facts.get("notes", [])
        out = self.plan_json_path()
        out.parent.mkdir(parents=True, exist_ok=True)
        (out.parent / "plan-facts.json").write_text(json.dumps(facts, indent=1, sort_keys=True, default=str) + "\n")
        # THE STATUS REPORT's totals line (tools/release_report.py), from the same inputs --report reads
        try:
            report = self.status_report(plan=plan)
            plan["report_totals"] = report["totals_line"]
        except Exception as exc:  # the plan still stands; the report says why it is missing
            plan["report_totals"] = None
            plan["notes"].append(f"status report unavailable ({type(exc).__name__}: {exc})")
        # THE FAMILY TABLE (AGENTS.md part 4): per family REUSE or BUILD with the reason (the binding and what of its
        # identity changed, or the merged file it shares), and whether its lanes record or keep their columns
        import release_families as RF
        fplan = self.plan().get("families") or {}
        plan["families"] = fplan
        out.write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
        for line in RF.render(fplan) + rp.lines(plan) + ["note: " + n for n in plan["notes"]]:
            self.say(line)
        self.say(f"== plan.json: {out}")
        return 0 if plan["publish"]["status"] == "ready" else 3

    # ------------------------------------------------------------ --report (tools/release_report.py)
    def report_json_path(self):
        return Path(getattr(self.args, "report_json", "") or (self.rel / "report.json"))

    def report_waiver_paths(self):
        """--owner-waiver and the waivers committed at the frozen source (docs/release/<version>-*waiver*.json)."""
        paths = [getattr(self.args, "owner_waiver", None)]
        src = Path(getattr(self, "src", None) or ROOT)
        paths += sorted(str(p) for p in (src / "docs" / "release").glob(f"{self.version}-*waiver*.json"))
        return [p for p in paths if p]

    def report_inputs(self):
        """THE ONE LOADER of the status report (--report, and the totals line --plan embeds): the evaluated
        ledger rows (read-only, the rows --status and the gate read), every release step's state, the
        waivers and the saved plan. Writes nothing."""
        notes = []
        try:
            if not ledger_on(self):
                rows = {}
                notes.append("requirements ledger not consulted: the families decide what is reused and the core "
                             "verify's admission is the one verification")
            else:
                rows = self.readiness_status() if self.state.get("commit") else self.readiness().plan()
        except Exception as exc:   # an unreadable ledger is a provenance problem, never a silent pass
            rows = {"requirements-ledger": dict(status="untested", action="complete-provenance", stage="pre",
                                                required=True, evidence=[], reasons=[
                                                    f"ledger unreadable: {type(exc).__name__}: {exc}"])}
            notes.append(f"ledger unreadable ({type(exc).__name__}: {exc})")
        steps = {}
        for step in self.selected_steps():
            st, detail = self.step_state(step)
            steps[step] = (st, detail, st == "held")
        waivers = release_report_module().waivers_from(self.report_waiver_paths(), self.state)
        return dict(rows=rows, steps=steps, waivers=waivers, plan=self.saved_plan(), notes=notes)

    def status_report(self, plan=None):
        rr = release_report_module()
        inputs = self.report_inputs()
        report = rr.build(self.version, self.commit, inputs["rows"], inputs["steps"], inputs["waivers"],
                          plan if plan is not None else inputs["plan"],
                          ledger_path=str(self.readiness().path))
        report["notes"] = inputs["notes"]
        return report

    def release_report(self):
        """--report: one row per ledger requirement and release step, each in exactly one of the seven states
        (docs/release/STATUS_REPORT.md), with its evidence, producing step and next action; writes
        report.json and report.md. Runs, rents and publishes nothing. Exit 0 when ready, 3 otherwise."""
        rr = release_report_module()
        self.say(f"== mojolearn release {self.version} --report (nothing runs, nothing is rented)")
        report = self.status_report()
        js, md = rr.write(report, self.report_json_path())
        for line in rr.lines(report) + ["note: " + n for n in report["notes"]]:
            self.say(line)
        self.say(f"== report.json: {js}; report.md: {md}")
        return 0 if report["ready"] else 3

    def write_waste(self):
        """waste.json beside the state after a real run (minimal: the saved plan's numbers + step seconds)."""
        if self.dry or getattr(self, "readonly", False):
            return None
        rp = release_plan_module()
        plan = self.saved_plan() or {}
        steps = {s: r.get("seconds") for s, r in (self.state.get("steps") or {}).items()
                 if isinstance(r, dict) and r.get("commit") == self.state.get("commit")
                 and isinstance(r.get("seconds"), (int, float))}
        waste = dict(plan.get("waste") or dict(schema=rp.WASTE_SCHEMA, version=self.version, commit=self.commit))
        waste.update(steps=steps, box_wait_seconds=steps.get("gate-boxes"), admission_seconds=steps.get("record"))
        try:
            return rp.write_waste(self.rel / "waste.json", waste)
        except OSError as exc:
            self.say(f"  waste.json not written: {exc}")
            return None

    def go(self):
        if getattr(self.args, "status", False):
            return self.status()
        if getattr(self.args, "plan", False):
            return self.release_plan()
        if getattr(self.args, "report", False):
            return self.release_report()
        steps = self.STEPS
        if self.args.only:
            wanted = self.args.only.split(",")
            unknown = [s for s in wanted if s not in steps]
            if unknown:
                raise SystemExit("release: unknown step(s) " + ", ".join(unknown) + "; steps: " + ", ".join(steps))
            steps = [s for s in steps if s in wanted]
        if getattr(self.args, "gpu_smoke", False):
            raise SystemExit("release: --gpu-smoke (the old wheel smokes) is gone: the GPU columns are the core verify "
                             "in gate-nvidia / gate-amd; drop --gpu-smoke")
        self.selected = list(steps)
        for redo in (self.args.redo.split(",") if self.args.redo else []):
            if redo not in self.STEPS:
                raise SystemExit("release: unknown --redo step " + redo)
            reason = (getattr(self.args, "rerun_reason", None) or "").strip()
            if not reason:
                raise SystemExit("release: --redo requires --rerun-reason naming the invalidated evidence or failed check")
            self.state.setdefault("rerun_requests", []).append(dict(step=redo, reason=reason, at=now()))
            self.state["steps"].pop(redo, None)
        if self.args.redo:
            self.save()
        self.say(f"== mojolearn release {self.version}{' (DRY RUN: nothing runs, nothing is rented)' if self.dry else ''}")
        self.banner()
        if self.dry:
            for step in steps:
                self.run_step(step)
            self.say("== end of plan (the " + " and ".join(self.PIPELINES)
                     + " pipelines run at once in a real run; see --status)")
            return 0
        ignore_hangup()
        try:
            status = self.schedule(steps)
        finally:
            self.stop_keeper()
            self.write_waste()
        ok = self.report(status)
        self.say("== done" if ok else "== stopped")
        return 0 if ok else 1

    # ------------------------------------------------------------ --status
    def step_state(self, step):
        rec = self.recorded(step)
        if rec:
            return "done", f"{rec['at']}: {rec.get('result', '')}"
        fail = (self.state.get("failures") or {}).get(step)
        if fail and fail.get("commit") == self.state.get("commit"):
            return ("held" if fail.get("held") else "failed"), f"{fail['at']}: {fail['error']}"
        return "owed", ""

    def rerun_action(self, step, st, states):
        if st == "done":
            if step in ("finish-line", "published", "record"):
                rec = self.recorded(step) or {}
                if sorted(rec.get("platforms", [])) != sorted(self.published_platforms()):
                    return "run it again for the newly published platform(s)"
            return "skip"
        missing = [d for d in self.NEEDS[step] if states.get(d) != "done"]
        if st == "held":
            return "run it again (with --publish)"
        if st == "failed":
            return "run it again" + (f" after {', '.join(missing)}" if missing else "")
        return "run it" + (f" after {', '.join(missing)}" if missing else "")

    def leg_status(self, name):
        vendor, arch = name.split("-", 1)
        rb, out = leg_layout(self.rel / "legs", self.args.build_backend, name)
        leg = Leg(name, vendor, arch, [], {}, rb, self.rel / "legs", out)
        if leg.running():
            return "running", f"pid {leg.pid()}, log {leg.log}", "wait for it"
        if leg.done(self.commit):
            ok, why = overlay_verified(read_json(leg.provenance_file), leg.out_dir)
            if ok:
                return "done", f"exit 0, proof of {self.commit[:12]}", "skip"
            return "failed", why, "relaunch it"
        doc = self.admitted_leg(name)
        if doc:
            return ("taken", f"built from {doc['built_from'][:12]} ({doc['provenance']}), admitted for "
                    f"{doc['admitted_for'][:12]}: {doc['because']}", "skip")
        if leg.exit_code() is not None:
            return "failed", f"exit {leg.exit_code()}, log {leg.log}", "relaunch it (the failed attempt is moved aside)"
        doc, why = self.find_reusable_leg(name, vendor, arch, write=False)
        if doc:
            return "owed", "", f"take the completed leg built from {doc['built_from'][:12]} ({doc['provenance']})"
        return "owed", f"no reusable leg: {why}", "launch it"

    def column_status(self, name, vendor, ok, out):
        work = self.rel / "columns"
        leg = ColumnLeg(name, vendor, [], work, out, ok)
        final = self.linux_final()
        if ok():
            return "done", f"wheel smoke PASSED for wheel {sha256(final)[:12]}", "skip"
        if leg.running():
            return "running", f"pid {leg.pid()}, log {leg.log}", "wait for it"
        if leg.exit_code() is not None:
            return "failed", f"exit {leg.exit_code()}, log {leg.log}", "relaunch it (the failed attempt is moved aside)"
        return "owed", "" if final else "no final Linux wheel yet", "launch it" if final else "launch it after linux-pack"

    def status(self):
        """--status: per pipeline, per leg and column, done / failed (with its
        log) / owed, and what a rerun would do. Runs nothing and writes nothing."""
        say = self.say
        c = self.state.get("commit")
        head = git_at(ROOT, "rev-parse", "HEAD") or "?"
        say(f"== mojolearn release {self.version}: status (read-only)")
        say(f"   state {self.state_path}" + ("" if self.state_path.is_file() else " (no state yet)"))
        if not ledger_on(self):
            say("   requirements ledger: not consulted (the families decide what is reused; the core verify admits)")
        elif c or self.readiness().path.exists():
            try:
                rows = self.readiness_status() if c else self.readiness().plan()
                counts = {s: sum(row["status"] == s for row in rows.values())
                          for s in ("passed", "failed", "untested")}
                say(f"   requirements ledger {self.readiness().path}: {counts}")
                assessed = sorted({row["source_revision"] for row in rows.values()})
                say("   assessed source: " + ", ".join(assessed))
                if not c and head not in assessed:
                    say("   HEAD has not been reconciled with this saved ledger; these results apply to the assessed source")
                families = {}
                for name, result in rows.items():
                    family = result.get("parent_requirement", name)
                    totals = families.setdefault(family, dict(passed=0, failed=0, untested=0))
                    totals[result["status"]] += 1
                for family, totals in families.items():
                    say(f"      {family}: {totals}")
                retained = sum(1 for result in rows.values() if result["status"] == "passed"
                               and result.get("tested_revision") not in (None, result["source_revision"]))
                say(f"   passed from evidence of an earlier source (retained, dependency-proven): {retained}")
                ready, blocked = self.waived(release_requirements.gate_rows(rows, "pre"))
                say("   pre-publication gate: " + ("READY" if ready else f"BLOCKED by {len(blocked)} required row(s)"))
                # Every row that still lacks evidence, grouped by family and reason.
                groups = {}
                for name, result in rows.items():
                    if result["status"] == "passed" or not result["required"] or result["stage"] != "pre":
                        continue
                    family = result.get("parent_requirement", name.split("/")[0])
                    reasons = result["reasons"] or ["(no reason recorded)"]
                    diffs = [r for r in reasons if r.startswith(("changed input:", "added input:", "removed input:"))]
                    reason = next((r for r in reasons if r not in diffs), reasons[0])
                    if diffs:
                        reason += " (inputs differ from the tested source)"
                    # One group per cause, not per lane: the lane is in the row name.
                    reason = re.sub(r"execution_environment/[^/]+/", "execution_environment/<lane>/", reason)
                    groups.setdefault((family, result["status"], result["action"], reason[:300]), []).append(name)
                for (family, st, action, reason), names in sorted(groups.items()):
                    say(f"      {family}: {len(names)} {st} / {action}: {reason}")
                    say("         e.g. " + ", ".join(names[:3]) + (f" (+{len(names) - 3})" if len(names) > 3 else ""))
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                say(f"   requirements ledger untested: {error}")
        if c:
            say(f"   source commit {c} (pinned at freeze; only --refreeze moves it)")
            say(f"   tooling: {ROOT} at {head[:12]}" + (" (the source commit)" if head == c else ""))
            if head != c:
                say(f"   source checkout: {self.source_checkout(create=False)}")
        else:
            say(f"   not frozen yet: a run freezes HEAD {head[:12]}")
        try:
            t = self.tooling()
            if t["dirty"]:
                say("   build tooling has uncommitted changes (no leg is reused across freezes): " + ", ".join(t["dirty"]))
        except Exception:
            pass
        states = {s: self.step_state(s)[0] for s in self.STEPS}
        actions = []

        def row(step, st, detail, action, indent="   "):
            say(f"{indent}{step:<18} {st:<8} {detail}")
            if action not in ("skip",):
                say(f"{indent}{'':<18} {'':<8} rerun: {action}")
                actions.append(f"{step}: {action}")

        groups = [("common", "common")] + [(p, p + " pipeline") for p in self.PIPELINES] + [("finish", "finish")]
        for group, title in groups:
            say(f"-- {title}")
            for step in self.STEPS:
                if self.PIPELINE_OF[step] != group:
                    continue
                st, detail = self.step_state(step)
                row(step, st, detail, self.rerun_action(step, st, states))
                if step == "linux-builds" and c:
                    plan = read_json(self.plan_path)
                    if not plan or plan.get("commit") != c:
                        say("      (the legs are decided by the reuse plan, not made for this commit yet)")
                    elif not plan.get("legs"):
                        say("      no build leg: every Linux binding is taken from the published wheel")
                    else:
                        for name in plan["legs"]:
                            row(name, *self.leg_status(name), indent="      ")
                shown = {"gpu-column-nvidia": ("nvidia",), "gpu-column-amd": ("amd",)}.get(step)
                if shown and c and self.gpu_smoke():
                    for name, vendor, ok, out in self.column_specs():
                        if name in shown:
                            row(name, *self.column_status(name, vendor, ok, out), indent="      ")
        summary = []
        for name, p in self.PIPELINES.items():
            steps = [s for s in self.STEPS if self.PIPELINE_OF[s] == name or any(
                s in self.NEEDS[t] and self.PIPELINE_OF[t] == name for t in self.STEPS)]
            bad = next((s for s in steps if states[s] in ("failed", "held")), None)
            if states[p["publish"]] == "done":
                summary.append(f"{name}: published")
            elif bad:
                summary.append(f"{name}: {states[bad]} at {bad}")
            else:
                summary.append(f"{name}: owed")
        say("== " + ", ".join(summary))
        say(f"   ledger: {self.ledger().where}")
        idle = release_box_watch.summary_line(self.state)
        if idle:
            say("   " + idle)
        if actions:
            say("   a rerun would: " + "; ".join(actions[:12]) + (" ..." if len(actions) > 12 else ""))
        else:
            say("   a rerun would do nothing: everything is done")
        return 0


def release_parser():
    """The release CLI (main); `tools/release.py candidate` (a measurement build, never a release candidate) parses
    its Release arguments with it too."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("version")
    ap.add_argument("--dry-run", action="store_true",
                    help="walk the step graph and run nothing (tool tests only; not part of the release flow: "
                         "--plan is the pre-release read)")
    ap.add_argument("--plan", action="store_true",
                    help="THE RELEASE PLAN (tools/release_plan.py): one decision with a reason per compile group, "
                         "identity lane x column, gate/producer, box and publish row; writes plan.json; runs nothing")
    ap.add_argument("--plan-json", default="", help="where --plan writes plan.json (default <release>/<commit12>/plan.json)")
    ap.add_argument("--plan-columns", default="nvidia,amd,cpu,ptx,apple",
                    help="the core verify columns --plan lists (every lane of each)")
    ap.add_argument("--report", action="store_true",
                    help="THE STATUS REPORT (tools/release_report.py): one row per ledger requirement and release "
                         "step, each passed / reused / failed / missing-execution / blocked-provenance / "
                         "not-applicable / waived, with evidence and the next action; writes report.json and "
                         "report.md; runs nothing")
    ap.add_argument("--report-json", default="", help="where --report writes report.json (default <release>/<commit12>/report.json)")
    ap.add_argument("--status", action="store_true",
                    help="per pipeline, leg and column: done / failed (with its log) / owed, and what a rerun "
                         "would do; runs nothing, writes nothing")
    ap.add_argument("--publish", choices=PUBLISH_CHOICES,
                    help="publish the wheels: none = the workflow's checks without uploading; testpypi = publish "
                         "to TestPyPI only; pypi = rehearse every package on TestPyPI first (testpypi-rehearsal: "
                         "upload, resolve, hash, macOS install + import), then publish to PyPI and compare "
                         "hashes only")
    ap.add_argument("--only", default="", help="comma-separated step names to run (others are skipped)")
    ap.add_argument("--redo", default="", help="comma-separated steps whose record is discarded first")
    ap.add_argument("--rerun-reason", help="specific invalidation/failure reason required with --redo")
    ap.add_argument("--owner-waiver", metavar="JSON",
                    help="owner-approved waiver: {prefixes, reason, approved_by}; matching blocked ledger rows are "
                         "reported WAIVED and logged in the release state, every other row still blocks")
    ap.add_argument("--requirements-configuration", metavar="JSON",
                    help="explicit qualification inputs (CPU target, full-workload recipes); retained in the release ledger")
    ap.add_argument("--refreeze", action="store_true",
                    help="move the frozen source commit to HEAD (the only way it moves); completed legs and "
                         "columns are kept where what they built or tested is unchanged")
    ap.add_argument("--source-checkout", default="",
                    help="an existing checkout at the frozen source commit (default: this checkout when its HEAD "
                         "is the source commit, else a worktree under the release directory)")
    # default: github for either layout (default_build_backend); cpu-box and gpu-legs by name
    ap.add_argument("--build-backend", default=None, choices=sorted(BUILD_BACKENDS))
    # THE macOS BUILD BACKEND (lane mac-speed-1, 2026-11-27; Andrew: GitHub's free STANDARD macOS runners may be
    # used, never a larger/xlarge label, a self-hosted runner or a rented Mac): `github` (the default) builds the
    # Apple wheel on macos-15 through tools/apple_github_build.py run; `laptop` is the old route on this Mac.
    ap.add_argument("--macos-build-backend", default="github", choices=MACOS_BUILD_BACKENDS,
                    help="where macos-build compiles the Apple wheel: github (free standard macOS runners, the "
                         "default) or laptop (this Mac, tools/mac_slot.py, the route before 2026-11-27)")
    # WHY NO GPU BY DEFAULT (Andrew 2026-10-13): identity and behavior are checked before merge on NVIDIA,
    # AMD, Apple and CPU; the release only builds, checks artifact integrity and publishes.
    # THE CORE VERIFY (2026-12-08): the release's one verification, always on; the old wheel route's options are
    # inert and kept so existing invocations (tools/release.py candidate) still parse
    ap.add_argument("--identity-on-wheels", action="store_true",
                    help="inert since 2026-12-08: the core verify on every device is always the one run")
    ap.add_argument("--core-lib-dir", default="",
                    help="where this machine's core libraries of the frozen source are (libmojolearn_core for the CPU "
                         "column, libmojolearn_core_metal_identical for the Apple column; tools/ops/capi_build.sh); "
                         "default <source checkout>/build/capi")
    ap.add_argument("--strict", action="store_true",
                    help="every SOFT check (tools/release_verdicts.py CHECK_CLASS: autograd smoke, adapters, runtime "
                         "units, measurement smoke, CPU runtime/autograd/adapter groups, box job exits, the TestPyPI "
                         "rehearsal's secondary checks) stops the release like a HARD one. Default: SOFT failures are "
                         "recorded in soft-failures.json, notified, and the release continues")
    # FAMILY REUSE IS THE DEFAULT (AGENTS.md part 4, Andrew 2026-11-28): the reuse plan builds only the families
    # with a changed binding identity (tools/release_families.py) and the one run records only their lanes; the
    # opt-in --reuse-unchanged (the per-lane selector) is removed. --rebuild-all is the full rebuild and record.
    ap.add_argument("--rebuild-all", action="store_true",
                    help="build every family and record every lane on every device (every check unit runs); default: "
                         "an unchanged family ships the previous release's bytes and keeps its recorded columns")
    ap.add_argument("--cpu-on", default="github", choices=("github", "laptop"),
                    help="inert since 2026-12-08: identity-cpu runs the CPU column of the core verify on this machine "
                         "(--core-lib-dir)")
    ap.add_argument("--families", default="",
                    help="inert since 2026-12-08: the core verify runs every lane of a column")
    ap.add_argument("--nvidia-columns", default="",
                    help="the NVIDIA columns of the core verify gate-nvidia runs on the held pod, comma list of "
                         "nvidia (sm_89), ptx (sm_80) (default nvidia,ptx)")
    ap.add_argument("--gpu-smoke", action="store_true",
                    help="refused since 2026-12-08 (the old GPU route: the wheel smokes against the old package's "
                         "table); the GPU columns are the core verify in gate-nvidia / gate-amd")
    # Inert since 2026-10-10 (Andrew 2026-10-10: identity runs ONCE; a mismatch is a bug to fix, never a reason to rerun): the
    # Apple cross-diff and release-check they steered are deleted; kept so
    # existing invocations still parse.
    ap.add_argument("--accept-moved", action="store_true", help="inert since 2026-10-10")
    ap.add_argument("--cpu-column", action="store_true", help="inert since 2026-10-10")
    ap.add_argument("--amd-expect-from", default="",
                    help="an NVIDIA release-build dir: run the AMD core-host probe against its STAGED copy")
    ap.add_argument("--smoke-via", default="lq", choices=["lq", "rent"],
                    help="lq (default): the NVIDIA and AMD columns run on the nv and amd boxes we hold, queued next "
                         "with `lq add --front` (tools/release_lq_smoke.py); rent: the old per-architecture rented smoke")
    ap.add_argument("--hopper-box", default="",
                    help="SSH target of a held Hopper box for the optional Hopper smoke (--smoke-via lq)")
    ap.add_argument("--smoke-branch", default="main",
                    help="the branch whose tree runs the smoke on the lq box (default main)")
    ap.add_argument('--gate-autograd-root', help='precompiled gate artifacts under nvidia/ and amd/, each with build-manifest.json (default release-dir/autograd-bin)')
    ap.add_argument("--smoke-gpu", default="", help="RunPod GPU(s) for the Linux smoke, |-separated, walked on no stock (default the 4090, L40S, L40, RTX 6000 Ada)")
    _amd_env = os.environ.get("MOJOLEARN_AMD_PROVIDER") or "auto"
    ap.add_argument("--amd-provider", default=_amd_env if _amd_env in ("auto", "runpod", "do", "hotaisle") else "auto",
                    choices=["auto", "runpod", "do", "hotaisle"],
                    help="where the AMD box rents. The gate's box (gate-boxes): auto = DigitalOcean, then Hot Aisle "
                         "(a 1x MI300X VM, tools/hotaisle_amd.sh); do or hotaisle pins one. The --gpu-smoke column: "
                         "auto = RunPod MI300X, then DigitalOcean MI325X; hotaisle is refused there "
                         "(default MOJOLEARN_AMD_PROVIDER, else auto)")
    ap.add_argument("--amd-build-provider", default=None, choices=list(AMD_BUILD_PROVIDERS),
                    help="where the AMD build leg rents: auto = DigitalOcean MI325X "
                         "(default MOJOLEARN_AMD_PROVIDER, else auto)")
    ap.add_argument("--state-dir", default="", help=argparse.SUPPRESS)
    return ap


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["candidate"]:
        import release_candidate
        return release_candidate.main(argv[1:], release=sys.modules[__name__])
    ap = release_parser()
    args = ap.parse_args(argv)
    if args.report and (args.plan or args.status or args.dry_run or args.only or args.redo or args.refreeze):
        ap.error("--report runs nothing; it takes no --plan, --status, --dry-run, --only, --redo or --refreeze")
    if args.plan:
        if args.status or args.only or args.redo or args.refreeze:
            ap.error("--plan runs nothing; it takes no --status, --only, --redo or --refreeze")
        args.dry_run = True
    # Current releases focus on identical. Explicit legacy selections remain
    # available for reproducing older layouts, and are recorded in every plan.
    try:
        modes = release_reuse.release_modes(default=("identical",))
    except ValueError as exc:
        ap.error(str(exc))
    args.release_modes = modes
    if not VERSION_RE.match(args.version):
        ap.error("version must look like 0.8.15 (or 0.9.0a1)")
    if args.status and (args.dry_run or args.only or args.redo or args.refreeze):
        ap.error("--status runs nothing; it takes no --dry-run, --only, --redo or --refreeze")
    if args.gpu_smoke:
        ap.error("--gpu-smoke (the old wheel smokes against the old package's table) is gone since 2026-12-08: the "
                 "GPU columns are the core verify in gate-nvidia / gate-amd")
    if args.hopper_box or args.smoke_via != "lq":
        ap.error("--hopper-box and --smoke-via steered the GPU wheel smokes (--gpu-smoke), which are gone")
    explicit = args.build_backend
    r = Release(args)  # resolves an unset --build-backend from the source's layout
    if modes != release_reuse.TIERS and args.build_backend not in ("cpu-box", "github"):
        ap.error("selected release tiers require --build-backend github or cpu-box; the GPU-leg backend "
                 "does not forward a tier selection")
    # Without --gpu-smoke a release rents no GPU: the Linux sets build on GitHub's free runners
    # (the default for either layout) or, by name, on RunPod CPU pods (no GPU either).
    no_gpu_ok = ("github", "cpu-box")
    if not args.gpu_smoke and args.build_backend not in no_gpu_ok:
        ap.error(f"--build-backend {args.build_backend} uses rented GPU boxes; without --gpu-smoke the Linux sets "
                 "build on GitHub's free runners (github) or RunPod CPU pods (cpu-box)"
                 + (f" (the default for this source is {default_build_backend(r.commit)})" if explicit else ""))
    return r.go()


if __name__ == "__main__":
    raise SystemExit(main())
