#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE RELEASE REHEARSAL: every release step that needs no rented box and publishes nothing, run long before the
release (lane w502, 2026-12-18; Andrew: "are we doing things redundantly that we should change for the next release?").

    pixi run python tools/release_rehearsal.py --plan              the units, their class and the inputs found; runs nothing
    pixi run python tools/release_rehearsal.py                     every unit
    pixi run python tools/release_rehearsal.py --only gh-auth,matlab-trial
    pixi run python tools/release_rehearsal.py --version 0.9.1     the inputs of another version's last build

WHY. At 0.9.1 these ran for the first time ever at the release, and each failed there, one freeze each: the MATLAB
toolbox workflow (a Linux step, two forms tests, the packaging flags, MATLAB R2023b's libstdc++), the Homebrew install
check on the laptop (stale Command Line Tools), the crates.io credential (cargo's own providers), the gate submit from a
lean release worktree (the dataset manifest missing), the verify-smoke dispatch from a detached checkout, and the Go
module path. A rehearsal finds them whenever the release tooling, a workflow it uses or an adapter's packaging changes
(docs/release/REHEARSAL.md says when), against the CURRENT checkout and the LAST green build of its version.

WHAT IT RUNS ON. The checkout's HEAD (its branch must be pushed: the GitHub units dispatch from it) and the inputs the
release tool left (tools/release_capi.py's own state, found as it finds it: Release(version).rel): the newest Linux
wheels of that version (the release's dist/linux or a measurement build's, whichever is newer), the release's macOS
wheels and native archives (dist/macos, native/macos) and its gate-inputs tag. No build is started; a unit whose input
does not exist is red and says which step makes it.

WHAT IT NEVER DOES (AGENTS.md hard rules; every command goes through refuse_forbidden, an allow-list on the argv that
runs, which refuses everything else by message, wrappers such as `bash -c`, `env`, `pixi run` included): no upload to
PyPI, TestPyPI, crates.io, CRAN or any registry; no tag, no push, no GitHub release created or changed; no dispatch of
the publishing workflows (release-provenance.yml, published-check.yml) or of any workflow but its two; no machine
rented, extended or created, never an Apple machine; no Mojo compiled; no full verify run here; no credential printed
(the install checks and the dry gate submit get an environment without them, clean_env; key files are checked for
presence and mode only). Its only writes outside this Mac are the two GitHub workflow runs it dispatches (the MATLAB
toolbox TRIAL and the verify smoke, both read-only for the repository; a TRIAL run's macOS jobs may be rerun) and the
verify smoke's wheel in R2 (the presigned download that workflow needs, as the release's own dispatch puts it there).

THE UNITS (each one's docstring says what it proves and what only the real release can prove):
  preflights (light)  git-ref, gh-auth, workflows, pypi-environments, immutable-releases, cargo-credential, r2-access,
                      box-keys, release-tool-preflight, julia-registration, go-module, brew-clt
  install checks      install-<language> for python, go, rust, cpp, julia, r, matlab, lean and brew (not mojo: it
                      compiles Mojo): tools/ops/install_checks.sh <language> on this Mac over the release's macOS wheels
                      and native archives (rust's is `cargo publish --dry-run --workspace`, r's is `R CMD build` + `R CMD
                      check --as-cran`, lean's is the Lake build; a toolchain not on this Mac is "not on this machine")
  gate-dry-submit     the GPU gate's submit resolved locally in a clean worktree of HEAD (scripts parse, the dataset
                      staging list and its pins, the box's job preflight run here); no box is rented or touched
  remote (GitHub)     matlab-trial (matlab-toolbox.yml with trial=true from this branch over the gate-inputs tag; a macOS
                      job GitHub did not acquire a runner for is rerun, at most twice), verify-smoke (verify-smoke.yml
                      dispatched from this branch on the last Linux core wheel, its verdict read)

PARALLEL PLAN (AGENTS.md hard rules; the laptop's rules: tests at most 4 workers, ONE heavy job at a time). The units are
independent. Three pools run at once: HEAVY (one worker: the install checks that compile or install a toolchain's
packages, rust, julia, r, lean, cpp (cmake at every core), matlab (the MEX), and go and brew, which also share
Homebrew's prefix and must never overlap), LIGHT (min(4, cores) workers: the preflights, the dry gate submit and the
python install check) and REMOTE (one thread per unit: they wait on GitHub and use no core here). Every command runs in
its own process group and is killed with it at its deadline (sh). The table is written when every unit ended.

OUTPUT. ~/mojolearn-evidence/release/<version>/rehearsal-<commit12>/: rehearsal.tsv (unit, status, seconds, log, line),
REHEARSAL.md (the same as a table), logs/<unit>.log; the install checks' own results under install/<language>/. Exit 1
when any unit is red, 0 otherwise ("not on this machine" is neither).
"""
import argparse
import base64
import concurrent.futures
import contextlib
import datetime as dt
import fnmatch
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import release_capi as RC  # noqa: E402  (the release tool: its state, its constants, its checks; tools/ops on sys.path)

GREEN, RED, ELSEWHERE = "green", "red", "not on this machine"
HEAVY, LIGHT, REMOTE = "heavy", "light", "remote"
#: the laptop's limit for concurrent light work (AGENTS.md / the laptop rule: tests at most 4 workers)
LIGHT_MAX = 4
#: GitHub's annotation on a job no runner took (a macOS job cancelled for runner capacity): rerun, not a red
NOT_ACQUIRED = "The job was not acquired by Runner"
MATLAB_RERUNS = 2


class Red(Exception):
    """The unit failed; its message is the table's line."""


class NotHere(Exception):
    """The unit cannot run on this machine (its toolchain is not here); neither green nor red."""


# ---------------------------------------------------------------- the guard: nothing that publishes, tags or rents
# AN ALLOW-LIST ON THE ARGV ACTUALLY EXECUTED (audit w502a, 2026-12-18; it was a deny-list of regular expressions over the
# joined words, which `gh api --method POST`, `bash -c '...'`, `env X=1 gh release ...`, `pixi run ...`, `sh
# tools/dataset_store.sh push`, curl, rclone and every command it did not name passed). Every command the rehearsal
# runs, and every command tools/ops/verify_smoke_dispatch.py runs for it (GuardedSubprocess), is one of the forms
# below; anything else is refused by message before it runs. No wrapper is accepted (env, pixi, sudo, an interpreter,
# `bash -c`): the guard reads the command that runs, never a string a shell will parse.

#: the workflows the rehearsal dispatches (its two remote units); every other `gh workflow run` is refused
DISPATCHABLE = ("matlab-toolbox.yml", "verify-smoke.yml")
#: the publishing workflows (tools/release_capi.py steps publish and published): never dispatched here
PUBLISHING = ("release-provenance.yml", "published-check.yml")
#: the repository scripts the rehearsal runs, by their path from the checkout's root (the cwd it runs them in), and the
#: words each may be given. Each was read for what it does with exactly those words (audit w502a):
#:   tools/ops/install_checks.sh <language>  installs the release's packages into fresh directories of the run
#:       (MOJOLEARN_RESULTS_DIR): a venv (python), a local tap of the run (brew: tapped by path, untapped after),
#:       /opt/mojolearn (go: only a directory it made itself), `cargo publish --dry-run --workspace` (rust: packs and
#:       builds, uploads nothing), a git repository of the run tagged locally (lean), `R CMD build/check/INSTALL` into
#:       the run's directory (r). No push, no upload, no box, no GitHub call.
#:   tools/dataset_store.sh release-job | release-keys  read the words given and tests/custom_models/*.json; no network,
#:       no credentials (every other subcommand reaches R2 or a box and is refused)
#:   tools/ops/job_preflight.sh <tree> <tree>/tools/release_core_columns.py <results> [K=V...]  `bash -n` of the job,
#:       the K=V paths exist, and the job's own `--preflight` only when it declares `# job-preflight:` (this one does not)
SCRIPTS = ("tools/ops/install_checks.sh", "tools/dataset_store.sh", "tools/ops/job_preflight.sh")
DATASET_WORDS = ("release-job", "release-keys")
#: the box and rental commands (a name anywhere in the command): the rehearsal never runs one, with any words
RENTERS = ("nvidia_central.sh", "cpu_central.sh", "do_amd_steward.sh", "dev_pod.sh", "gpu_queue_box.sh", "lq",
           "runpodctl", "doctl", "ssh", "scp", "rsync")
#: commands that run another command: never accepted, so the guard always reads the command that runs
WRAPPERS = ("env", "pixi", "sudo", "doas", "xargs", "nohup", "timeout", "gtimeout", "nice", "time", "exec", "eval",
            "python", "python3", "perl", "ruby", "node", "osascript", "zsh", "fish", "make", "uv", "pip", "pip3")


def refuse_forbidden(argv):
    """Raise Red, naming the rule, unless ARGV is one of the commands the rehearsal runs (the note above: an allow-list
    on the argv that is executed; the module note WHAT IT NEVER DOES)."""
    words = [str(a) for a in argv]
    shown = " ".join(words)[:160]

    def no(why):
        raise Red("refused: `%s` %s; the rehearsal never does" % (shown, why))

    if not words:
        no("is empty")
    exe, rest = os.path.basename(words[0]), words[1:]
    lowered = [w.lower() for w in words]
    if (exe == "aws" and "ec2" in rest) or exe == "scw" or any("macstadium" in w or "scaleway" in w for w in lowered):
        no("creates an Apple machine (never: AGENTS.md hard rule)")
    if exe in RENTERS or any(os.path.basename(w) in RENTERS for w in words):
        no("rents, extends or releases a machine")
    if exe in WRAPPERS:
        no("runs a command inside `%s`, which the guard cannot read (every command runs directly)" % exe)
    if exe == "twine" or any("upload.pypi.org" in w or "pypi.org/legacy" in w for w in lowered):
        no("uploads to PyPI")
    if exe == "cargo":
        no("uploads a crate to crates.io" if "publish" in rest and "--dry-run" not in rest else
           "runs cargo directly (install-rust's `cargo publish --dry-run` runs inside tools/ops/install_checks.sh)")
    if exe == "gh":
        return _gh_allowed(rest, no)
    if exe == "git":
        return _git_allowed(rest, no)
    if exe == "brew":
        if rest in (["config"], ["doctor"]):
            return None
        no("changes Homebrew (the rehearsal runs `brew config` and `brew doctor` only)")
    if exe in ("bash", "sh"):
        return _script_allowed(rest, no)
    no("is not a command the rehearsal runs")


def _gh_allowed(rest, no):
    if rest[:1] == ["release"]:
        no("creates or changes a GitHub release" if rest[1:2] and rest[1] in ("create", "upload", "edit", "delete")
           else "is a gh release command the rehearsal does not run")
    if rest == ["auth", "status"]:
        return None
    if rest[:1] == ["api"]:
        for i, w in enumerate(rest):
            method = None
            if w in ("-X", "--method"):
                method = rest[i + 1] if i + 1 < len(rest) else ""
            elif w.startswith("--method="):
                method = w.split("=", 1)[1]
            elif w.startswith("-X") and len(w) > 2:
                method = w[2:]
            if method is not None and method.upper() != "GET":
                no("changes the repository through the API")
            # (a field or an input makes gh send a POST)
            if w in ("-f", "-F", "--field", "--raw-field", "--input") or \
                    w.startswith(("--field=", "--raw-field=", "--input=")):
                no("changes the repository through the API")
        return None
    if rest[:2] == ["workflow", "run"]:
        wf = rest[2] if len(rest) > 2 else ""
        if wf in PUBLISHING:
            no("dispatches a publishing workflow")
        if wf not in DISPATCHABLE:
            no("dispatches a workflow the rehearsal does not run (only %s)" % ", ".join(DISPATCHABLE))
        pairs = list(zip(rest, rest[1:]))
        if wf == "matlab-toolbox.yml" and ("-f", "trial=true") not in pairs:
            no("dispatches the MATLAB toolbox workflow without `-f trial=true` (the run on the gate tag is the "
               "release's: it makes the publish gate's mltbx row)")
        return None
    if rest[:2] in (["run", "list"], ["run", "view"]):
        return None
    if rest[:2] == ["run", "rerun"] and "--failed" in rest:
        return None
    no("is a gh command the rehearsal does not run")


def _rehearsal_tree(path):
    p = Path(path)
    return p.name == "gate-tree" and p.parent.name.startswith("rehearsal-")


def _git_allowed(rest, no):
    while rest[:1] == ["-C"]:
        rest = rest[2:]
    if rest[:1] in (["push"], ["tag"]):
        no("pushes or tags")
    if rest[:1] == ["rev-parse"]:
        return None
    if rest[:2] == ["worktree", "add"] and "--detach" in rest and len(rest) >= 2 and _rehearsal_tree(rest[-2]):
        return None
    if rest[:2] == ["worktree", "remove"] and _rehearsal_tree(rest[-1]):
        return None
    if rest[:1] == ["worktree"]:
        no("touches a worktree that is not the rehearsal's own (<out>/rehearsal-<commit12>/gate-tree, detached)")
    no("is a git command the rehearsal does not run")


def _script_allowed(rest, no):
    if len(rest) == 2 and rest[0] == "-n":
        return None   # parse only: runs nothing of the file
    if not rest or rest[0].startswith("-"):
        no("runs a shell with options the guard does not read (only `bash -n <file>` and %s)" % ", ".join(SCRIPTS))
    script, args = rest[0], rest[1:]
    if script not in SCRIPTS:
        no("runs a script the rehearsal does not run (only %s)" % ", ".join(SCRIPTS))
    if script == "tools/ops/install_checks.sh" and (len(args) != 1 or args[0] not in INSTALL):
        no("runs the install checks for other than one of %s" % ", ".join(INSTALL))
    if script == "tools/dataset_store.sh" and args[:1] not in [[w] for w in DATASET_WORDS]:
        no("runs tools/dataset_store.sh other than %s (every other subcommand reaches R2 or a box)"
           % " or ".join(DATASET_WORDS))
    if script == "tools/ops/job_preflight.sh" and (len(args) < 2 or not args[1].endswith("/" + RC.COLUMN_JOB)):
        no("runs the job preflight on a job other than %s" % RC.COLUMN_JOB)
    return None


class GuardedSubprocess:
    """The `subprocess` of the modules the rehearsal calls (tools/ops/verify_smoke_dispatch.py dispatch and
    smoke_verdict run gh themselves): every run passes refuse_forbidden first; the rest is the real module."""

    def __getattr__(self, name):
        return getattr(subprocess, name)

    def run(self, argv, *a, **k):
        refuse_forbidden(argv)
        return subprocess.run(argv, *a, **k)


#: a command's deadline when its unit names none: no command waits without end
DEFAULT_TIMEOUT = 900
#: the variables that carry a credential, never handed to a command that needs none (the install checks, the dry gate
#: submit): what they print cannot hold a token they never had
SECRET_ENV = re.compile(r"TOKEN|SECRET|PASSW|CREDENTIAL|_KEY$|_KEY_ID$|^AWS_|^R2_|^TWINE_|^RUNPOD|^DIGITALOCEAN|"
                        r"^GH_|^GITHUB_|^CARGO_REGISTR")


def clean_env(**extra):
    """os.environ less every credential-bearing variable (SECRET_ENV), plus EXTRA."""
    env = {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k)}
    env.update(extra)
    return env


def _kill_group(p):
    """Stop P's whole process group (it was started in its own session): TERM, then, once P has ended or after 10 s,
    KILL to the group for whatever of it is still there (a child that ignored TERM); no group left ends it."""
    for sig, wait in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(p.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            p.wait(timeout=wait)
            if sig == signal.SIGKILL:
                return
        except subprocess.TimeoutExpired:
            continue


def sh(argv, log, env=None, cwd=None, timeout=DEFAULT_TIMEOUT, split=False):
    """Run ARGV (after refuse_forbidden) in its own process group with its whole output appended to LOG; (rc, output),
    or (rc, stdout, stderr) with SPLIT. At TIMEOUT the whole group is killed (a script's children too), rc 124."""
    refuse_forbidden(argv)
    words = [str(a) for a in argv]
    log.parent.mkdir(parents=True, exist_ok=True)
    out = err = ""
    try:
        p = subprocess.Popen(words, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                             cwd=str(cwd or ROOT), start_new_session=True)
    except FileNotFoundError as e:
        rc, err = 127, "not found: %s\n" % e
    else:
        try:
            out, err = p.communicate(timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            _kill_group(p)
            try:
                out, err = p.communicate(timeout=30)
            except subprocess.TimeoutExpired:   # a child that left the group still holds the pipes
                out, err = "", "(the output was lost: a child outside the group held the pipes)\n"
            rc, err = 124, "stopped at the %ss deadline (its process group killed)\n%s" % (timeout, err or "")
    out, err = out or "", err or ""
    with open(log, "a") as fh:
        fh.write("$ %s\n%s%s\n[rc %d]\n" % (" ".join(words), out, err, rc))
    return (rc, out, err) if split else (rc, out + err)


def tail(text, n=3):
    return " | ".join(ln.strip() for ln in text.strip().splitlines()[-n:])[:300]


# ---------------------------------------------------------------- the context: the checkout and the release's inputs
class Context:
    def __init__(self, version, out, commit, branch, inputs):
        self.version, self.out, self.commit, self.branch, self.inputs = version, out, commit, branch, inputs

    def log(self, unit):
        return self.out / "logs" / ("%s.log" % unit)

    def need_branch(self):
        """The branch the GitHub units dispatch from (`--ref`): never a detached checkout (0.9.1: the verify-smoke
        dispatch from one sent `--ref HEAD`)."""
        if not self.branch or self.branch == "HEAD":
            raise Red("detached checkout: the GitHub units dispatch from a pushed branch (`--ref <branch>`); check out "
                      "a branch at this commit and push it")
        return self.branch


def release_of(version):
    """tools/release_capi.py's Release of VERSION (its state under ~/mojolearn-evidence/release/<version>/), or None
    when it has no frozen commit."""
    args = argparse.Namespace(version=version, publish=None, only="", redo="", plan=False, refreeze=False,
                              macos_libs="", modes="", record_all=False, crates=False)
    r = RC.Release(args)
    return r if r.commit else None


def find_inputs(version):
    """The inputs of the LAST green build of VERSION, as the release tool left them (no build is started):
      linux    (dist, commit, where) the newest Linux wheels with a core wheel of VERSION: the release's dist/linux or a
               measurement build's (~/mojolearn-evidence/measurement-builds/<c12>/, build-linux done)
      macos    (dist, native, commit) the release's dist/macos and native/macos (build-macos)
      gate_tag the release's gate-inputs tag (its candidate step staged it: state gate_assets)
    Each is None when it does not exist. An unreadable release state is never a traceback: the release's inputs are
    then None and found["state"] says why."""
    found = {"linux": None, "macos": None, "gate_tag": None}
    core = "mojolearn_core-%s-" % version
    linux = []
    try:
        r = release_of(version)
    except (OSError, ValueError) as e:
        r, found["state"] = None, "the release state of %s is unreadable: %s" % (version, e)
    if r:
        sums = r.dist("linux") / "SHA256SUMS"
        if sums.is_file() and any(p.name.startswith(core) for p in r.dist("linux").glob("*.whl")):
            linux.append((sums.stat().st_mtime, r.dist("linux"), r.commit, "release %s %s" % (version, r.commit[:12])))
        if (r.dist("macos") / "SHA256SUMS").is_file() and (r.native("macos") / "NATIVE-SHA256SUMS").is_file():
            found["macos"] = (r.dist("macos"), r.native("macos"), r.commit)
        if r.state.get("gate_assets"):
            found["gate_tag"] = r.gate_tag
    for state in sorted((RC.EVIDENCE / "measurement-builds").glob("*/capi-state.json")):
        try:
            s = json.loads(state.read_text())
        except (OSError, ValueError):
            continue
        commit = s.get("commit") or ""
        if (s.get("steps") or {}).get("build-linux", {}).get("status") != "done" or not commit:
            continue
        dist = state.parent / commit[:12] / "dist" / "linux"
        sums = dist / "SHA256SUMS"
        if sums.is_file() and any(p.name.startswith(core) for p in dist.glob("*.whl")):
            linux.append((sums.stat().st_mtime, dist, commit, "measurement build %s" % commit[:12]))
    if linux:
        _, dist, commit, where = max(linux, key=lambda t: t[0])
        found["linux"] = (dist, commit, where)
    return found


# ---------------------------------------------------------------- GitHub helpers
def gh_json(argv, log):
    """gh's STDOUT as JSON (its stderr, a notice or a warning, is logged and never parsed)."""
    rc, out, err = sh(["gh", *argv], log, timeout=300, split=True)
    if rc != 0:
        raise Red("gh %s failed (rc %d): %s" % (" ".join(argv[:3]), rc, tail(out + err)))
    try:
        return json.loads(out) if out.strip() else None
    except ValueError:
        raise Red("gh %s printed no JSON: %s" % (" ".join(argv[:3]), tail(out + err)))


def dispatch_inputs(text):
    """The workflow_dispatch inputs of a workflow file's TEXT: {name: required}, or None when it has no
    workflow_dispatch. An indentation reader of the `on:` block (no YAML library is needed for these keys)."""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"^(\s*)workflow_dispatch:\s*$", ln)
        if not m:
            continue
        base = len(m.group(1))
        inputs, at, required = {}, None, None
        for nxt in lines[i + 1:]:
            if not nxt.strip() or nxt.lstrip().startswith("#"):
                continue
            ind = len(nxt) - len(nxt.lstrip())
            if ind <= base:
                break
            if re.match(r"^\s*inputs:\s*$", nxt):
                at = ind
                continue
            if at is None:
                continue
            if ind == at + 2:
                name = nxt.strip().rstrip(":")
                inputs[name] = False
                required = name
            elif ind > at + 2 and required and re.match(r"^\s*required:\s*true\b", nxt):
                inputs[required] = True
        return inputs
    if re.search(r"^\s*workflow_dispatch:", text, re.M) or re.search(r"^on:.*\bworkflow_dispatch\b", text, re.M):
        return {}
    return None


def workflow_inputs():
    """THE INPUTS THE RELEASE PASSES to each workflow it dispatches: workflow -> the input names. release-provenance.yml
    and published-check.yml from tools/release_capi.py (step_publish, step_published: gh_run's dicts; a test reads the
    source so this cannot drift); verify-smoke.yml from tools/ops/verify_smoke_dispatch.py's own command
    (verify_smoke_argv); matlab-toolbox.yml as docs/release/MATLAB.md dispatches it (tag; trial for this rehearsal);
    apple-release-build.yml its commit."""
    import verify_smoke_dispatch as VS
    argv = VS.verify_smoke_argv("ref", "0" * 40, "0.0.0", "w", "u", "d", "t", python="3.12")
    smoke = {argv[i + 1].split("=", 1)[0] for i, a in enumerate(argv) if a == "-f"}
    return {
        # (lane w506) seal_sha256: the sealed candidate's release-seal.json (publication.publish_upload's inputs)
        "release-provenance.yml": {"publish", "candidate_tag", "manifest_sha256", "seal_sha256"},
        "published-check.yml": {"version", "candidate_tag"},
        # the tail's one dispatch (tools/release_tool/tail.py tail)
        "release-tail.yml": {"version", "candidate_tag", "manifest_sha256", "seal_sha256", "state_tag", "state_sha256",
                             "crates", "channels", "token"},
        VS.WORKFLOW: smoke,
        # (lane w505) token: the dispatcher's word at the end of the run-name (the release's toolbox step and the trial)
        "matlab-toolbox.yml": {"tag", "trial", "token"},
        "apple-release-build.yml": {"commit"},
        # (lane w525) the CPU columns on GitHub's runners: the step cpu-runners passes exactly these (its own constant)
        RC.CPU_COLUMN_WORKFLOW: set(RC.CPU_COLUMN_INPUTS),
    }


def pypi_environments(text):
    """The GitHub environments release-provenance.yml's publishing jobs name (its Trusted Publishers'), expanded over
    both targets (`${{ inputs.publish }}`: testpypi, pypi) and the matrix's plugins (`plugin: [nvidia, amd]`)."""
    plugins = []
    m = re.search(r"^\s*plugin:\s*\[([^\]]*)\]", text, re.M)
    if m:
        plugins = [p.strip() for p in m.group(1).split(",") if p.strip()]
    names = set()
    for m in re.finditer(r"^\s*environment:\s*\n\s*name:\s*(\S.*?)\s*$", text, re.M):
        template = m.group(1)
        for target in ("testpypi", "pypi"):
            one = template.replace("${{ inputs.publish }}", target)
            if "${{ matrix.plugin }}" in one:
                names.update(one.replace("${{ matrix.plugin }}", p) for p in plugins)
            else:
                names.add(one)
    return sorted(names)


#: a macOS job of matlab-toolbox.yml (its matrices name the macOS leg arch maca64: "mex and tests (maca64)", "install
#: into a clean MATLAB (maca64)"); only these are rerun for runner capacity
MAC_JOB = re.compile(r"\b(maca64|macos)\b", re.I)
#: the trial's own result artifact (matlab-toolbox.yml: `mltbx-trial-result` in a trial, `mltbx-result` on the gate tag)
TRIAL_ARTIFACT, GATE_ARTIFACT = "mltbx-trial-result", "mltbx-result"


def not_acquired(jobs, annotations):
    """The names of the macOS jobs (MAC_JOB) of a run that ended without a runner (NOT_ACQUIRED in their annotations:
    GitHub cancelled a macOS job for runner capacity), given `gh run view --json jobs`'s jobs and {job id: [annotation
    messages]}. A Linux job is never one: its red is red."""
    out = []
    for j in jobs or []:
        if j.get("conclusion") in ("success", "skipped", None) or not MAC_JOB.search(j.get("name") or ""):
            continue
        if any(NOT_ACQUIRED in (msg or "") for msg in annotations.get(j.get("databaseId"), [])):
            out.append(j.get("name") or str(j.get("databaseId")))
    return out


# ---------------------------------------------------------------- the units
UNITS = {}


def unit(name, kind):
    def wrap(fn):
        UNITS[name] = (kind, fn)
        return fn
    return wrap


@unit("git-ref", LIGHT)
def u_git_ref(ctx, log):
    """PROVES: HEAD is on a branch that is pushed and equal to its upstream, so the GitHub units (and a release tool
    dispatching from this checkout) can name it as `--ref`. ONLY THE RELEASE: the frozen commit's own push."""
    branch = ctx.need_branch()
    rc, up = sh(["git", "rev-parse", "@{u}"], log)
    if rc != 0:
        raise Red("branch %s has no upstream: push it (git push -u origin %s)" % (branch, branch))
    if up.strip() != ctx.commit:
        raise Red("branch %s at %s is not its upstream's %s: push it" % (branch, ctx.commit[:12], up.strip()[:12]))
    return "branch %s at %s, pushed" % (branch, ctx.commit[:12])


@unit("gh-auth", LIGHT)
def u_gh_auth(ctx, log):
    """PROVES: gh is installed and logged in (the release dispatches and reads every workflow and release through it).
    ONLY THE RELEASE: the token's scopes for creating releases (never exercised here)."""
    if not shutil.which("gh"):
        raise Red("no gh on PATH (the release drives GitHub with it)")
    rc, text = sh(["gh", "auth", "status"], log)
    if rc != 0:
        raise Red("gh is not logged in: %s" % tail(text))
    return "gh logged in"


@unit("workflows", LIGHT)
def u_workflows(ctx, log):
    """PROVES: every workflow the release dispatches exists on the DEFAULT branch with workflow_dispatch (GitHub
    dispatches only those), and this checkout's copy (the one the frozen commit will carry) declares every input the
    release passes and requires none it does not pass. ONLY THE RELEASE: the runs themselves."""
    repo = gh_json(["api", "repos/" + RC.REPO], log) or {}
    default = repo.get("default_branch") or "main"
    problems, seen = [], []
    for wf, passed in sorted(workflow_inputs().items()):
        doc = gh_json(["api", "repos/%s/contents/.github/workflows/%s?ref=%s" % (RC.REPO, wf, default)], log) or {}
        remote = base64.b64decode(doc.get("content") or "").decode("utf-8", "replace")
        if dispatch_inputs(remote) is None:
            problems.append("%s: not on %s with workflow_dispatch" % (wf, default))
            continue
        local = ROOT / ".github" / "workflows" / wf
        if not local.is_file():
            problems.append("%s: not in this checkout" % wf)
            continue
        declared = dispatch_inputs(local.read_text()) or {}
        missing = sorted(passed - set(declared))
        unpassed = sorted(k for k, req in declared.items() if req and k not in passed)
        if missing:
            problems.append("%s: does not declare %s" % (wf, ", ".join(missing)))
        if unpassed:
            problems.append("%s: requires %s, which the release does not pass" % (wf, ", ".join(unpassed)))
        seen.append(wf)
    if problems:
        raise Red("; ".join(problems))
    return "%d workflows on %s, inputs as the release passes them" % (len(seen), default)


@unit("pypi-environments", LIGHT)
def u_pypi_environments(ctx, log):
    """PROVES: the GitHub environments of PyPI's and TestPyPI's Trusted Publishers (release-provenance.yml's publishing
    jobs, which hold id-token: write) exist in the repository. ONLY THE RELEASE: PyPI's acceptance of the OIDC token
    (the Trusted Publisher's registration on PyPI), which no request short of an upload proves."""
    text = (ROOT / ".github" / "workflows" / "release-provenance.yml").read_text()
    want = pypi_environments(text)
    if not want:
        raise Red("release-provenance.yml names no environment")
    if "id-token: write" not in text:
        raise Red("release-provenance.yml grants no id-token: write (Trusted Publishing needs it)")
    have = {e.get("name") for e in (gh_json(["api", "repos/%s/environments" % RC.REPO], log) or {}).get(
        "environments", [])}
    missing = [n for n in want if n not in have]
    if missing:
        raise Red("environments missing in %s: %s" % (RC.REPO, ", ".join(missing)))
    # THE REF THE CHANNELS RUN FROM (lane w506, 2026-12-19): release-provenance.yml is dispatched on the branch
    # release/<version>-channels (the current tooling), never on the candidate's tag. An environment whose
    # "Deployment branches and tags" names its own patterns must allow that branch, or the publishing job is refused
    # after everything is verified (2026-12-19: the environments allowed only `release-candidate-*` tags)
    ref = "release/%s-channels" % ctx.version
    closed = []
    for name in want:
        doc = gh_json(["api", "repos/%s/environments/%s/deployment-branch-policies" % (RC.REPO, name)], log) or {}
        policies = doc.get("branch_policies") or []
        if policies and not any(p.get("type", "branch") == "branch" and fnmatch.fnmatchcase(ref, p.get("name", ""))
                                for p in policies):
            closed.append("%s (allows %s)" % (name, ", ".join("%s %s" % (p.get("type", "branch"), p.get("name"))
                                                             for p in policies)))
    if closed:
        raise Red("these environments do not allow the branch %s: %s. In GitHub, Settings, Environments, each one, "
                  "\"Deployment branches and tags\": add the branch pattern release/*-channels" % (ref, "; ".join(closed)))
    return "%d environments, each allows %s: %s" % (len(want), ref, ", ".join(want))


#: the channel each unit speaks for, in the readiness table of every channel (READINESS.md beside REHEARSAL.md; the
#: same table the release tool makes for the sealed artifacts before the first upload: tools/release_tool/channels.py)
CHANNEL_OF = {"pypi-environments": "pypi", "cargo-credential": "crates", "install-rust": "crates",
              "julia-registration": "julia", "install-julia": "julia", "go-module": "go", "install-go": "go",
              "install-lean": "lean", "install-r": "r", "install-brew": "homebrew", "brew-clt": "homebrew",
              "install-matlab": "matlab", "matlab-trial": "matlab", "install-cpp": "archives",
              "distribution-readiness": "every index"}


@unit("distribution-readiness", LIGHT)
def u_distribution(ctx, log):
    """PROVES: what a channel can refuse for reasons that are not the product, from the last build's real files, before
    anything is frozen (tools/ops/release_channels.py, the one table): every wheel fits PyPI's file limit for its
    project, each macOS wheel's platform tag has a hosted runner for the import jobs, the version is free on PyPI and
    on crates.io, each crate's files fit crates.io's limit, and which wheels the TestPyPI rehearsal will leave out
    (TestPyPI's own limit: never red). ONLY THE RELEASE: the uploads themselves."""
    from release_tool import channels as CH
    wheels = []
    for key in ("linux", "macos"):
        if ctx.inputs.get(key):
            wheels += sorted(Path(ctx.inputs[key][0]).glob("*.whl"))
    if not wheels:
        raise NotHere("no built wheels of %s to read (build-linux, build-macos)" % ctx.version)
    rows = CH.artifact_rows(wheels, ctx.version, CH.crate_bytes(ROOT))
    # (CRAN refuses a Description that opens with the package name: read here, long before the CRAN form)
    bad = CH.cran_description_problem(ROOT)
    rows.append(("r", "CRAN's rule for the Description field's opening (r/mojolearn/DESCRIPTION)",
                 CH.RED if bad else CH.GREEN, bad or "it does not open with the package name"))
    with open(log, "a") as fh:
        for channel, what, state, evidence in rows:
            fh.write("%-9s %-6s %s: %s\n" % (channel, state, what, evidence))
    red = ["%s: %s: %s" % (c, w, e) for c, w, s, e in rows if s == CH.RED]
    if red:
        raise Red("; ".join(red)[:900])
    return "%d wheels: %s" % (len(wheels), "; ".join("%s %s" % (c, w) for c, w, _s, _e in rows)[:300])


@unit("immutable-releases", LIGHT)
def u_immutable(ctx, log):
    """PROVES: immutable releases are enabled (the candidate step refuses to stage without them). ONLY THE RELEASE:
    the staging itself."""
    doc = gh_json(["api", "repos/%s/immutable-releases" % RC.REPO], log) or {}
    if doc.get("enabled") is not True:
        raise Red("immutable releases are not enabled in %s (docs/release/IMMUTABLE.md)" % RC.REPO)
    return "enabled"


@unit("cargo-credential", LIGHT)
def u_cargo_credential(ctx, log):
    """PROVES: cargo is on PATH and finds a crates.io credential by its own rules (tools/release_capi.py
    cargo_credential_source: the environment, a credential provider such as cargo:macos-keychain, or credentials.toml;
    0.9.1 missed the providers). The token is never read or printed. ONLY THE RELEASE: that the token is valid and has
    the publish scope (cargo's refusal at the upload)."""
    if not shutil.which("cargo"):
        raise Red("no cargo on PATH (the crates step publishes with it)")
    where = RC.cargo_credential_source()
    if not where:
        raise Red("cargo finds no crates.io credential (docs/release/RUST.md)")
    return where


@unit("r2-access", LIGHT)
def u_r2(ctx, log):
    """PROVES: the R2 credentials file is there and lists the bucket (one object; read only): every box job's results
    and the verify smoke's wheel go through it. ONLY THE RELEASE: the uploads."""
    import box_persist as BP
    try:
        url = BP.Signer().url("GET", "", 120, query={"list-type": "2", "max-keys": "1"})
    except SystemExit as e:
        raise Red("R2 credentials: %s" % e)
    code, _ = BP.http_get(url, None, 60)
    with open(log, "a") as fh:
        fh.write("list max-keys=1: http %s\n" % code)
    if code != 200:
        raise Red("R2 listing answered http %s" % code)
    return "R2 lists the bucket"


#: the rental keys the release's boxes need (each tool's own default path, overridable as there)
KEY_FILES = (
    ("RunPod (tools/cpu_central.sh, tools/nvidia_central.sh)", "MOJOLEARN_RUNPOD_KEY_FILE", "~/.mojolearn_runpod_key"),
    ("DigitalOcean (tools/do_amd_steward.sh)", "MOJOLEARN_DO_TOKEN_FILE", "~/.mojolearn_do_token"),
    ("R2 (tools/box_persist.py)", "MOJOLEARN_R2_CREDS", "~/.mojolearn_r2"),
)


@unit("box-keys", LIGHT)
def u_box_keys(ctx, log):
    """PROVES: the boxes' API key files exist, are not empty and are readable by this user only (mode 600). Their
    contents are never read. ONLY THE RELEASE: that the provider accepts them (a rental, which a rehearsal never makes)."""
    problems = []
    for name, var, default in KEY_FILES:
        path = Path(os.path.expanduser(os.environ.get(var) or default))
        if not path.is_file():
            problems.append("%s: no %s" % (name, path))
        elif path.stat().st_size == 0:
            problems.append("%s: %s is empty" % (name, path))
        elif path.stat().st_mode & 0o077:
            problems.append("%s: %s is readable by others (mode %o; chmod 600)" % (name, path, path.stat().st_mode & 0o777))
    if problems:
        raise Red("; ".join(problems))
    return "%d key files present, mode 600" % len(KEY_FILES)


@unit("release-tool-preflight", LIGHT)
def u_release_tool_preflight(ctx, log):
    """PROVES: the release tool's own preflight of every step (tools/release_capi.py preflight(version): each step's
    inputs and credentials checked without running it) passes. ONLY THE RELEASE: the steps."""
    if not hasattr(RC, "preflight"):
        raise Red("needs w501's hook preflight(version) -> [(step, ok, line)] in tools/release_capi.py")
    rows = list(RC.preflight(ctx.version))
    with open(log, "a") as fh:
        for step, ok, line in rows:
            fh.write("%-17s %-5s %s\n" % (step, "ok" if ok else "RED", line))
    bad = ["%s: %s" % (s, line) for s, ok, line in rows if not ok]
    if bad:
        raise Red("; ".join(bad))
    return "%d steps' preflights pass" % len(rows)


@unit("julia-registration", LIGHT)
def u_julia(ctx, log):
    """PROVES: julia/Mojolearn.jl meets the preconditions of General's registration that can be read locally
    (docs/release/JULIA.md's table): the name, a UUID, a plain version equal to capi/VERSION.txt, [compat] for every
    dependency and julia with no wildcard or open upper bound, a licence, no build step, tests, the Artifacts.toml
    template. ONLY THE RELEASE: the registry's own checks (name distance, UUID uniqueness) and the load on its runner,
    which needs the release's public archives."""
    try:
        import tomllib
    except ImportError:   # (a Python before 3.11: the same reader's package, as tools/ops/capi_wheel.py does)
        try:
            import tomli as tomllib
        except ImportError:
            raise Red("needs Python 3.11+ (tomllib) or tomli to read Project.toml; run it with `pixi run python3`")
    pkg = ROOT / "julia" / "Mojolearn.jl"
    try:
        proj = tomllib.loads((pkg / "Project.toml").read_text())
    except (OSError, ValueError) as e:
        raise Red("julia/Mojolearn.jl/Project.toml: %s" % e)
    problems = []
    name = proj.get("name", "")
    if not re.fullmatch(r"[A-Z][A-Za-z0-9]{4,}", name) or re.search(r"julia|jl", name, re.I):
        problems.append("name %r: capital first, letters and digits, at least 5, no julia or jl" % name)
    if not re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", proj.get("uuid", "")):
        problems.append("uuid %r is not a UUID" % proj.get("uuid"))
    version = proj.get("version", "")
    import check_versions   # tools/ops is on sys.path (release_capi)
    line = RC.read_versions()["source"]
    source = check_versions.stated("julia/Mojolearn.jl/Project.toml", line)
    if version == source and check_versions.DEVELOPMENT.match(line):
        pass   # (a tree between two releases says 0.9.2-DEV; freeze-version writes the plain version over it)
    elif not re.fullmatch(r"\d+\.\d+\.\d+", version):
        problems.append("version %r has prerelease or build data" % version)
    elif version != source:
        problems.append("version %s is not capi/VERSION.txt's %s" % (version, source))
    compat = proj.get("compat") or {}
    deps = set(proj.get("deps") or {}) | set(proj.get("weakdeps") or {}) | set(proj.get("extras") or {}) | {"julia"}
    for d in sorted(deps):
        spec = str(compat.get(d, "")).strip()
        if not spec:
            problems.append("no [compat] for %s" % d)
        elif "*" in spec or ">=" in spec or spec.startswith(">"):
            problems.append("[compat] %s = %r has no upper bound" % (d, spec))
    if not (pkg / "LICENSE").is_file():
        problems.append("no LICENSE in julia/Mojolearn.jl")
    if (pkg / "deps" / "build.jl").exists():
        problems.append("a build step (deps/build.jl)")
    if not (pkg / "test" / "runtests.jl").is_file():
        problems.append("no test/runtests.jl")
    if not (ROOT / "packaging" / "julia" / "Artifacts.toml.in").is_file():
        problems.append("no packaging/julia/Artifacts.toml.in (the Artifacts.toml template)")
    if problems:
        raise Red("; ".join(problems))
    return "%s %s %s: %d compat entries" % (name, version, proj.get("uuid"), len(deps))


@unit("go-module", LIGHT)
def u_go(ctx, log):
    """PROVES: the Go module's path is the repository's own GitHub path (github.com/<repo>/<GO_MODULE_DIR>, the path the
    record step's tag go/mojolearn/v<semver> serves; Andrew 2026-12-18: no vanity path), the version can be a Go tag,
    and nothing under go/ still names the old mojolearn.org path. ONLY THE RELEASE: the tag on GitHub and the module
    proxy's fetch of it (docs/release/GO.md step 3)."""
    want = "github.com/%s/%s" % (RC.REPO, RC.GO_MODULE_DIR)
    mod = ROOT / RC.GO_MODULE_DIR / "go.mod"
    if not mod.is_file():
        raise Red("no %s" % mod.relative_to(ROOT))
    m = re.search(r"^module\s+(\S+)", mod.read_text(), re.M)
    if not m or m.group(1) != want:
        raise Red("%s says module %s, not %s" % (mod.relative_to(ROOT), m.group(1) if m else "nothing", want))
    try:
        tag = RC.go_module_tag(ctx.version)
    except RC.Failed as e:
        raise Red(str(e))
    stale = [str(p.relative_to(ROOT)) for d in ("go",) for p in (ROOT / d).rglob("*")
             if p.is_file() and p.suffix in (".go", ".mod", ".md", ".sh") and "mojolearn.org/go" in p.read_text(errors="replace")]
    if stale:
        raise Red("the old path mojolearn.org/go is still named in %s" % ", ".join(stale[:5]))
    return "module %s, tag %s" % (want, tag)


@unit("brew-clt", LIGHT)
def u_brew_clt(ctx, log):
    """PROVES: Homebrew on this Mac does not report stale Command Line Tools (0.9.1's brew install check failed on
    them). ONLY THE RELEASE: nothing more; install-brew below proves the formula itself."""
    if sys.platform != "darwin" or not shutil.which("brew"):
        raise NotHere("Homebrew on macOS only")
    _, config = sh(["brew", "config"], log)
    _, doctor = sh(["brew", "doctor"], log, timeout=600)
    clt = re.search(r"^CLT:\s*(.*)$", config, re.M)
    if re.search(r"Command Line Tools[^\n]*(outdated|too old)|update[^\n]*Command Line Tools", doctor, re.I):
        raise Red("brew doctor: the Command Line Tools are outdated (CLT %s): softwareupdate --install, or reinstall "
                  "them" % (clt.group(1) if clt else "?"))
    return "CLT %s" % (clt.group(1) if clt else "?")


#: the install checks on this Mac: language -> (heavy, the commands one of which must be on PATH). Heavy: every one
#: that compiles (rust, julia, r, lean, go, cpp's cmake build at every core, matlab's MEX) or installs into Homebrew's
#: prefix (go, brew), one at a time. NOT mojo (audit w502a): its check compiles a Mojo program (`mojo build`), and
#: nothing in the rehearsal compiles Mojo on the laptop; its row is the Linux build's and smoke-macos's at the release.
INSTALL = {
    "rust": (True, ("cargo",)), "julia": (True, ("julia",)), "r": (True, ("R",)), "lean": (True, ("lake",)),
    "go": (True, ("go",)), "brew": (True, ("brew",)), "cpp": (True, ("cmake",)), "matlab": (True, ("octave", "matlab")),
    "python": (False, ("python3",)),
}


def install_unit(lang):
    def fn(ctx, log):
        if sys.platform != "darwin":
            raise NotHere("the rehearsal's install checks are the Mac's (the Linux build runs them on the CPU box)")
        tools = INSTALL[lang][1]
        if not any(shutil.which(t) for t in tools):
            raise NotHere("no %s on PATH" % " or ".join(tools))
        mac = ctx.inputs.get("macos")
        if not mac:
            raise Red("no macOS wheels and native archives of %s (the release's build-macos makes dist/macos and "
                      "native/macos)%s" % (ctx.version, ("; " + ctx.inputs["state"]) if ctx.inputs.get("state") else ""))
        dist, native, _commit = mac
        res = ctx.out / "install" / lang
        if res.exists():
            shutil.rmtree(res)
        # (no credential reaches the check: rust's `cargo publish --dry-run` needs no token, and none can be printed)
        env = clean_env(INSTALL_DIST=str(dist), INSTALL_NATIVE=str(native), MOJOLEARN_RESULTS_DIR=str(res))
        rc, text = sh(["bash", "tools/ops/install_checks.sh", lang], log, env=env, timeout=7200)
        summary = res / "SUMMARY.md"
        body = summary.read_text(errors="replace") if summary.is_file() else ""
        line = re.search(r"^- %s: (.*)$" % re.escape(lang), body, re.M)
        result = re.search(r"^result: (.*)$", body, re.M)
        said = line.group(1) if line else (result.group(1) if result else tail(text))
        if said.startswith("not on this machine"):
            raise NotHere(said)
        if rc != 0 or not said.startswith("green"):
            raise Red("%s (rc %d; %s)" % (said[:240], rc, res))
        return said[:240]
    fn.__doc__ = ("PROVES: tools/ops/install_checks.sh %s on this Mac over the last release's macOS wheels and native "
                  "archives: the package installed as a user installs it and its program run. ONLY THE RELEASE: the "
                  "row of the frozen commit's own packages (Linux on the CPU box; brew in smoke-macos)." % lang)
    return fn


for _lang, (_heavy, _tools) in INSTALL.items():
    unit("install-" + _lang, HEAVY if _heavy else LIGHT)(install_unit(_lang))


#: the GPU gate's job environment words as tools/release_capi.py gate() passes them (the staging rule reads the script
#: name and NC_FILTER / NC_KEYS_ONLY only, which the gate never sets)
def gate_words(ctx, vendor="nvidia"):
    """(lane w505) ONE DEFINITION: tools/release_capi.py Release.gate_env, every part asked (the release's own words);
    with no frozen release of the version, a Release of it held in memory at HEAD (its state is read, never saved)."""
    r = release_of(ctx.version)
    if r is None:
        args = argparse.Namespace(version=ctx.version, publish=None, only="", redo="", plan=False, refreeze=False,
                                  macos_libs="", modes="", record_all=False, crates=False)
        r = RC.Release(args)
        r.state["commit"] = ctx.commit
    return list(r.gate_env(vendor))


@unit("gate-dry-submit", LIGHT)
def u_gate_dry(ctx, log):
    """PROVES: the GPU gates' submit resolves from a clean worktree of HEAD, as tools/release_capi.py gate() makes one:
    the box scripts parse, the release-job rule says whether the release checks' files are staged, every file the
    staging lists has its pin in that worktree's bench/results/dataset_store/manifest.tsv (0.9.1: a lean release
    worktree had none), and tools/ops/job_preflight.sh (the box's submit-time check) passes when run here. No box is
    rented, synced or contacted: tools/nvidia_central.sh and tools/do_amd_steward.sh are never run (the guard refuses
    them with any words); the two pieces of their submit that need no box (dataset_store.sh release-job / release-keys,
    job_preflight.sh) run here, so no lease or idle deadline of a box that is up is touched. The real staging on an up
    box (`dataset_store.sh stage-release` over ssh) is not done. ONLY THE RELEASE: the staging's downloads on the box
    and the job itself."""
    tree = ctx.out / "gate-tree"
    # (audit w502a) never `git worktree prune`: it drops every other worktree's registration whose directory is not
    # there (another agent's on an unmounted path). A registration of this path whose directory is gone is taken over
    # by `add --force`, which touches only this path.
    if tree.exists():
        sh(["git", "worktree", "remove", "--force", tree], log)
        shutil.rmtree(tree, ignore_errors=True)
    rc, text = sh(["git", "worktree", "add", "--force", "--detach", tree, ctx.commit], log, timeout=1800)
    if rc != 0:
        raise Red("git worktree add of %s failed: %s" % (ctx.commit[:12], tail(text)))
    env = {k: v for k, v in clean_env().items() if k != "MOJOLEARN_DATASET_MANIFEST"}
    try:
        problems = []
        for script in (RC.COLUMN_JOB, "tools/ops/capi_gpu_gate_job.sh", "tools/ops/core_verify_column.sh",
                       "tools/ops/patched_tree.sh", "tools/ops/install_checks.sh", "tools/ops/job_preflight.sh"):
            if not (tree / script).is_file():
                problems.append("no %s in the worktree" % script)
            elif sh(["bash", "-n", tree / script], log, cwd=tree)[0] != 0:
                problems.append("%s does not parse" % script)
        words = gate_words(ctx)
        staged = sh(["sh", "tools/dataset_store.sh", "release-job", Path(RC.COLUMN_JOB).name, *words], log,
                    env=env, cwd=tree)[0] == 0
        keys = []
        if staged:
            rc, out = sh(["sh", "tools/dataset_store.sh", "release-keys"], log, env=env, cwd=tree)
            keys = [k for k in out.split() if "/" in k] if rc == 0 else []
            if rc != 0:
                problems.append("release-keys failed: %s" % tail(out))
            manifest = tree / "bench" / "results" / "dataset_store" / "manifest.tsv"
            if not manifest.is_file():
                problems.append("no bench/results/dataset_store/manifest.tsv in the gate's worktree: the staging "
                                "refuses (`git sparse-checkout add bench/results/dataset_store`)")
            else:
                pinned = {ln.split("\t", 1)[0] for ln in manifest.read_text().splitlines() if ln.strip()}
                unpinned = [k for k in keys if k not in pinned]
                if unpinned:
                    problems.append("%d staged files have no pin: %s" % (len(unpinned), ", ".join(unpinned[:5])))
        rc, out = sh(["bash", "tools/ops/job_preflight.sh", tree, tree / RC.COLUMN_JOB, "", *words], log, env=env,
                     cwd=tree)
        if rc != 0:
            problems.append("job preflight: " + "; ".join(ln for ln in out.splitlines() if "FAIL" in ln)[:300])
        if problems:
            raise Red("; ".join(problems))
        return "scripts parse; %s; job preflight passes" % (
            "%d staged files pinned" % len(keys) if staged else "the gate stages no release files")
    finally:
        sh(["git", "worktree", "remove", "--force", tree], log)


@unit("verify-smoke", REMOTE)
def u_verify_smoke(ctx, log, poll=60, limit=7200):
    """PROVES: verify-smoke.yml dispatches from this branch (`--ref`, never a detached HEAD) on the last Linux build's
    core wheel, and its verdict (tools/ops/verify_smoke_dispatch.py smoke_verdict) is green: the workflow, the smoke
    script and verify over the installed wheel. ONLY THE RELEASE: the run on the frozen commit's own wheel, which the
    audit step gates."""
    branch = ctx.need_branch()
    linux = ctx.inputs.get("linux")
    if not linux:
        raise Red("no Linux wheels of %s (a measurement build or the release's build-linux makes them)" % ctx.version)
    dist, commit, where = linux
    import verify_smoke_dispatch as VS
    # (audit w502a) the module runs gh itself: its subprocess is the guarded one, so its dispatch and its reads pass
    # refuse_forbidden like every command of this tool (the R2 upload of the wheel is its one write, an HTTP PUT)
    VS.subprocess = GuardedSubprocess()
    with open(log, "a") as fh, contextlib.redirect_stdout(fh):
        try:
            token = VS.dispatch(dist, ref=branch, commit=commit, release=ctx.version)
        except SystemExit as e:
            raise Red("not dispatched: %s" % e)

    def gh_read(argv):
        rc, out, err = sh(argv, log, timeout=300, split=True)
        if rc != 0:
            raise SystemExit("verify smoke: %s failed: %s" % (" ".join(argv[:4]), tail(out + err)))
        return out
    start = time.time()
    while True:
        try:
            state, line = VS.smoke_verdict(ctx.version, commit, token, RC.REPO, gh=gh_read)
        except SystemExit as e:
            state, line = "missing", str(e)
        with open(log, "a") as fh:
            fh.write("%s %s: %s\n" % (RC.now(), state, line))
        if state == "green":
            return "%s (%s)" % (line, where)
        if state == "red":
            raise Red(line)
        if state == "missing" and time.time() - start > 900:
            raise Red("the dispatched run never appeared: %s" % line)
        if time.time() - start > limit:
            raise Red("no verdict after %ds: %s" % (limit, line))
        time.sleep(poll)


@unit("matlab-trial", REMOTE)
def u_matlab(ctx, log, poll=60, limit=4 * 3600):
    """PROVES: .github/workflows/matlab-toolbox.yml runs green as a TRIAL from this branch (`-f trial=true`: the
    branch's workflow and MATLAB files over the gate-inputs tag's native archives; docs/release/MATLAB.md): the mex
    builds, the forms tests on both platforms, the packaging and the toolbox's install, and the run's result artifact
    is the trial's own (mltbx-trial-result; never mltbx-result, the gate's). The run is found as THIS dispatch's: its
    run-name `matlab-toolbox TRIAL <tag> ...`, this branch, dispatched by this gh user, created after the dispatch
    (never "the latest run"; two such runs are red). A macOS job GitHub did not acquire a runner for (annotation "The
    job was not acquired by Runner") is rerun, at most twice, and read on its new attempt; any other red is red, a macOS
    job included (the workflow lets the macOS legs fail without failing the run: the release would then ship the
    toolbox for Linux only). ONLY THE RELEASE: the run on the frozen commit's own gate-inputs tag, whose result is the
    publish gate's mltbx row (a trial's result is marked trial and refused there)."""
    branch = ctx.need_branch()
    tag = ctx.inputs.get("gate_tag")
    if not tag:
        raise Red("no gate-inputs tag of %s (the release's candidate step stages it)" % ctx.version)
    actor = (gh_json(["api", "user"], log) or {}).get("login")
    if not actor:
        raise Red("gh api user named no login (the trial is found by the user who dispatched it)")
    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=30)
    # (lane w505, w502a's NEED) a token of this dispatch at the end of the run-name (matlab-toolbox.yml `token`): the
    # trial is found by it, not by user and time alone
    import secrets
    token = secrets.token_hex(6)
    rc, text = sh(["gh", "workflow", "run", "matlab-toolbox.yml", "--repo", RC.REPO, "--ref", branch,
                   "-f", "tag=" + tag, "-f", "trial=true", "-f", "token=" + token], log)
    if rc != 0:
        raise Red("not dispatched: %s" % tail(text))
    run_id, start, reruns, want_attempt = None, time.time(), 0, 1
    while run_id is None:
        runs = gh_json(["run", "list", "--repo", RC.REPO, "--workflow", "matlab-toolbox.yml", "--branch", branch,
                        "--event", "workflow_dispatch", "--user", actor, "--limit", "20",
                        "--json", "databaseId,createdAt,displayTitle"], log) or []
        run_id = find_trial(runs, tag, since, token)
        if run_id is None:
            if time.time() - start > 600:
                raise Red("the dispatched trial never appeared in the run list")
            time.sleep(15)
    while True:
        view = gh_json(["run", "view", run_id, "--repo", RC.REPO, "--json", "status,conclusion,attempt,jobs,url"],
                       log) or {}
        if view.get("status") != "completed" or int(view.get("attempt") or 1) < want_attempt:
            if time.time() - start > limit:
                raise Red("run %s not done after %ds" % (run_id, limit))
            time.sleep(poll)
            continue
        jobs = view.get("jobs") or []
        bad = [j for j in jobs if j.get("conclusion") not in ("success", "skipped")]
        notes = {}
        for j in bad:
            got = gh_json(["api", "repos/%s/check-runs/%s/annotations" % (RC.REPO, j.get("databaseId"))], log) or []
            notes[j.get("databaseId")] = [a.get("message") for a in got]
        idle = not_acquired(jobs, notes)
        others = [j.get("name") or str(j.get("databaseId")) for j in bad
                  if (j.get("name") or str(j.get("databaseId"))) not in idle]
        if idle and not others and reruns < MATLAB_RERUNS:
            reruns += 1
            want_attempt = int(view.get("attempt") or 1) + 1
            rc, text = sh(["gh", "run", "rerun", run_id, "--failed", "--repo", RC.REPO], log)
            if rc != 0:
                raise Red("rerun of run %s (no runner for %s) failed: %s" % (run_id, ", ".join(idle), tail(text)))
            time.sleep(poll)
            continue
        if not bad and view.get("conclusion") == "success":
            got = gh_json(["api", "repos/%s/actions/runs/%s/artifacts" % (RC.REPO, run_id)], log) or {}
            names = sorted(a.get("name") for a in got.get("artifacts") or [])
            if TRIAL_ARTIFACT not in names or GATE_ARTIFACT in names:
                raise Red("run %s is green but its artifacts are %s: a trial's result is %s, never %s" % (
                    run_id, ", ".join(names) or "none", TRIAL_ARTIFACT, GATE_ARTIFACT))
            return "run %s green (attempt %s; %d runner reruns; artifact %s)" % (
                run_id, view.get("attempt"), reruns, TRIAL_ARTIFACT)
        failed = ["%s: %s" % (j.get("name"), s.get("name")) for j in bad for s in j.get("steps") or []
                  if s.get("conclusion") == "failure"]
        raise Red("run %s %s: %s%s%s" % (
            run_id, view.get("conclusion"), "; ".join(failed[:6]) or "red jobs " + ", ".join(others or idle),
            ("; no runner for %s" % ", ".join(idle)) if idle else "",
            "; macOS legs red in a run GitHub calls green (the release would ship the toolbox for Linux only)"
            if view.get("conclusion") == "success" else ""))


def find_trial(runs, tag, since, token=""):
    """THE TRIAL THIS DISPATCH MADE among `gh run list`'s RUNS (already this branch's, workflow_dispatch, this gh
    user's): run-name `matlab-toolbox TRIAL <TAG> [<matlab release>] [<TOKEN>]` (matlab-toolbox.yml run-name), created
    at or after SINCE (the dispatch time less 30 s for the clocks), and, with TOKEN (lane w505: the dispatch's own word),
    the run-name's last word is TOKEN. Its databaseId, None when not listed yet; Red when two match (two trials of one
    tag dispatched together: the rehearsal cannot tell which is its own)."""
    mine = [r for r in runs if (r.get("displayTitle") or "").split()[:3] == ["matlab-toolbox", "TRIAL", tag]
            and (not token or (r.get("displayTitle") or "").split()[-1] == token)
            and dt.datetime.fromisoformat(r["createdAt"].replace("Z", "+00:00")) >= since]
    if len(mine) > 1:
        raise Red("%d matlab-toolbox TRIAL %s runs were dispatched by this user since %s (runs %s): the rehearsal cannot "
                  "tell which is its own; run one rehearsal at a time" % (
                      len(mine), tag, since.strftime("%H:%M:%SZ"), ", ".join(str(r["databaseId"]) for r in mine)))
    return str(mine[0]["databaseId"]) if mine else None


# ---------------------------------------------------------------- the driver
def run_one(name, ctx):
    kind, fn = UNITS[name]
    log = ctx.log(name)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("# %s (%s) %s at %s\n" % (name, kind, RC.now(), ctx.commit[:12]))
    start = time.time()
    try:
        status, line = GREEN, fn(ctx, log)
    except NotHere as e:
        status, line = ELSEWHERE, str(e)
    except Red as e:
        status, line = RED, str(e)
    except (RC.Failed, RC.Owed) as e:
        status, line = RED, str(e)
    except Exception as e:  # a crash of a unit is its red, never the rehearsal's end
        with open(log, "a") as fh:
            fh.write(traceback.format_exc())
        status, line = RED, "crashed: %s: %s" % (type(e).__name__, e)
    return dict(unit=name, status=status, seconds=int(time.time() - start), log=str(log), line=line)


def run_units(names, ctx, light_workers=None):
    """Every unit of NAMES at once in its pool (the module note PARALLEL PLAN); the rows in NAMES' order."""
    light_workers = max(1, min(LIGHT_MAX, light_workers or (os.cpu_count() or 1)))
    by_kind = {k: [n for n in names if UNITS[n][0] == k] for k in (HEAVY, LIGHT, REMOTE)}
    rows = {}
    with concurrent.futures.ThreadPoolExecutor(1) as heavy, \
            concurrent.futures.ThreadPoolExecutor(light_workers) as light, \
            concurrent.futures.ThreadPoolExecutor(max(1, len(by_kind[REMOTE]))) as remote:
        pools = {HEAVY: heavy, LIGHT: light, REMOTE: remote}
        futures = {pools[k].submit(run_one, n, ctx): n for k in (REMOTE, HEAVY, LIGHT) for n in by_kind[k]}
        for f in concurrent.futures.as_completed(futures):
            rows[futures[f]] = f.result()
    return [rows[n] for n in names]


def write_table(ctx, rows):
    ctx.out.mkdir(parents=True, exist_ok=True)
    clean = [dict(r, line=" ".join(str(r["line"]).split())) for r in rows]
    with open(ctx.out / "rehearsal.tsv", "w") as fh:
        fh.write("unit\tstatus\tseconds\tlog\tline\n")
        for r in clean:
            fh.write("%(unit)s\t%(status)s\t%(seconds)d\t%(log)s\t%(line)s\n" % r)
    red = sum(r["status"] == RED for r in rows)
    with open(ctx.out / "REHEARSAL.md", "w") as fh:
        fh.write("# release rehearsal %s at %s (%s)\n\nresult: %s\n\n| unit | status | seconds | log | line |\n"
                 "|---|---|---|---|---|\n" % (ctx.version, ctx.commit[:12], ctx.branch,
                                              "green" if not red else "red: %d unit(s)" % red))
        for r in clean:
            fh.write("| %s | %s | %d | %s | %s |\n" % (r["unit"], r["status"], r["seconds"], Path(r["log"]).name,
                                                      r["line"].replace("|", "/")))
    # THE READINESS OF EVERY CHANNEL (lane w506; Andrew, 2026-12-19: "we should test for every language first"): the
    # same rows by channel, one table, before anything is frozen. The release tool makes this table again for the
    # sealed artifacts and publishes to no channel while a row is red (tools/release_tool/channels.py readiness_gate)
    with open(ctx.out / "READINESS.md", "w") as fh:
        fh.write("# readiness of every channel, rehearsed: %s at %s\n\n| channel | what was tested | result | evidence |\n"
                 "|---|---|---|---|\n" % (ctx.version, ctx.commit[:12]))
        for r in sorted(clean, key=lambda r: (CHANNEL_OF.get(r["unit"], "the release"), r["unit"])):
            fh.write("| %s | %s | %s | %s: %s |\n" % (CHANNEL_OF.get(r["unit"], "the release"), r["unit"], r["status"],
                                                     Path(r["log"]).name, r["line"].replace("|", "/")))
    return red


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--only", default="", help="comma list of units (default: every unit)")
    ap.add_argument("--plan", action="store_true", help="the units, their class and the inputs found; runs nothing")
    ap.add_argument("--version", default="", help="the version whose last build is the input (default capi/VERSION.txt)")
    args = ap.parse_args(argv)
    names = list(UNITS)
    if args.only:
        asked = [n.strip() for n in args.only.split(",") if n.strip()]
        unknown = [n for n in asked if n not in UNITS]
        if unknown:
            ap.error("unknown unit(s) %s; the units: %s" % (", ".join(unknown), ", ".join(UNITS)))
        names = [n for n in UNITS if n in asked]
    try:
        version = args.version or RC.read_versions()["source"]
        commit = RC.git("rev-parse", "HEAD")
        branch = RC.git("rev-parse", "--abbrev-ref", "HEAD")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
        ap.error("this checkout gives no version or commit (%s: %s)" % (type(e).__name__, e))
    if not RC.VERSION_RE.match(version):
        ap.error("version %r is not a release version" % version)
    out = RC.EVIDENCE / "release" / version / ("rehearsal-" + commit[:12])
    ctx = Context(version, out, commit, branch, find_inputs(version))
    if args.plan:
        print("release rehearsal %s at %s (%s) -> %s" % (version, commit[:12], branch, out))
        for k, v in ctx.inputs.items():
            print("  input %-8s %s" % (k, v if v else "none"))
        for n in names:
            kind, fn = UNITS[n]
            print("  %-24s %-6s %s" % (n, kind, (fn.__doc__ or "").split(". ")[0].replace("\n", " ")[:150]))
        return 0
    rows = run_units(names, ctx)
    red = write_table(ctx, rows)
    for r in rows:
        print("%-24s %-19s %5ds  %s" % (r["unit"], r["status"], r["seconds"], r["line"][:140]))
    print("rehearsal %s: %s (%s)" % ("green" if not red else "RED", out / "REHEARSAL.md", "%d red" % red))
    return 1 if red else 0


if __name__ == "__main__":
    raise SystemExit(main())
