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

WHAT IT NEVER DOES (AGENTS.md hard rules; every command goes through refuse_forbidden, which refuses by message): no
upload to PyPI, TestPyPI, crates.io, CRAN or any registry; no tag, no push, no GitHub release created or changed; no
dispatch of the publishing workflows (release-provenance.yml, published-check.yml); no machine rented, extended or
created, never an Apple machine. Its only writes outside this Mac are the two GitHub workflow runs it dispatches (the
MATLAB toolbox TRIAL and the verify smoke, both read-only for the repository) and the verify smoke's wheel in R2 (the
presigned download that workflow needs, as the release's own dispatch puts it there).

THE UNITS (each one's docstring says what it proves and what only the real release can prove):
  preflights (light)  git-ref, gh-auth, workflows, pypi-environments, immutable-releases, cargo-credential, r2-access,
                      box-keys, release-tool-preflight, julia-registration, go-module, brew-clt
  install checks      install-<language> for python, go, rust, cpp, julia, r, matlab, lean, mojo and brew:
                      tools/ops/install_checks.sh <language> on this Mac over the release's macOS wheels and native
                      archives (rust's is `cargo publish --dry-run --workspace`, r's is `R CMD build` + `R CMD check
                      --as-cran`, lean's is the Lake build; a toolchain not on this Mac is "not on this machine")
  gate-dry-submit     the GPU gate's submit resolved locally in a clean worktree of HEAD (scripts parse, the dataset
                      staging list and its pins, the box's job preflight run here); no box is rented or touched
  remote (GitHub)     matlab-trial (matlab-toolbox.yml with trial=true from this branch over the gate-inputs tag; a macOS
                      job GitHub did not acquire a runner for is rerun, at most twice), verify-smoke (verify-smoke.yml
                      dispatched from this branch on the last Linux core wheel, its verdict read)

PARALLEL PLAN (AGENTS.md hard rules; the laptop's rules: tests at most 4 workers, ONE heavy job at a time). The units are
independent. Three pools run at once: HEAVY (one worker: the install checks that compile or install a toolchain's
packages, mojo, rust, julia, r, lean, and go and brew, which also share Homebrew's prefix and must never overlap), LIGHT
(min(4, cores) workers: the preflights, the dry gate submit and the light install checks python, cpp, matlab) and
REMOTE (one thread per unit: they wait on GitHub and use no core here). The table is written when every unit ended.

OUTPUT. ~/mojolearn-evidence/release/<version>/rehearsal-<commit12>/: rehearsal.tsv (unit, status, seconds, log, line),
REHEARSAL.md (the same as a table), logs/<unit>.log; the install checks' own results under install/<language>/. Exit 1
when any unit is red, 0 otherwise ("not on this machine" is neither).
"""
import argparse
import base64
import concurrent.futures
import contextlib
import datetime as dt
import json
import os
import re
import shutil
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
FORBIDDEN = (
    (r"\bgh release (create|upload|edit|delete)\b", "creates or changes a GitHub release"),
    (r"\bgh workflow run (release-provenance|published-check)\.yml\b", "dispatches a publishing workflow"),
    (r"\bgh api\b.*(\s-X\s*(POST|PATCH|PUT|DELETE)\b|\s-[fF]\s|\s--(raw-)?field\b|\s--input\b)",
     "changes the repository through the API"),
    (r"\bgit (push|tag)\b", "pushes or tags"),
    (r"\bcargo publish\b(?!.*--dry-run)", "uploads a crate to crates.io"),
    (r"\btwine\b|\bpypi\.org/legacy\b", "uploads to PyPI"),
    (r"\b(nvidia_central|cpu_central)\.sh (up|extend|lease|down)\b", "rents, extends or releases a machine"),
    (r"\bdo_amd_steward\.sh (up|extend|down)\b", "rents, extends or releases a machine"),
    (r"\bdev_pod\.sh\b|\brunpodctl\b|\bdoctl\b", "rents a machine"),
    (r"\baws ec2\b|\bmacstadium\b|\bscaleway\b|\bscw\b", "creates an Apple machine (never: AGENTS.md hard rule)"),
)


def refuse_forbidden(argv):
    """Raise Red, naming the rule, when ARGV would publish, tag, push or rent (the module note WHAT IT NEVER DOES)."""
    joined = " ".join(str(a) for a in argv)
    for pattern, why in FORBIDDEN:
        if re.search(pattern, joined):
            raise Red("refused: `%s` %s; the rehearsal never does" % (joined[:160], why))


def sh(argv, log, env=None, cwd=None, timeout=None):
    """Run ARGV (after refuse_forbidden) with its whole output appended to LOG; (rc, output)."""
    refuse_forbidden(argv)
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        p = subprocess.run([str(a) for a in argv], capture_output=True, text=True, env=env, cwd=str(cwd or ROOT),
                           timeout=timeout)
        rc, text = p.returncode, (p.stdout or "") + (p.stderr or "")
    except FileNotFoundError as e:
        rc, text = 127, "not found: %s\n" % e
    except subprocess.TimeoutExpired as e:
        rc, text = 124, "stopped at the %ss deadline\n%s" % (timeout, e.output or "")
    with open(log, "a") as fh:
        fh.write("$ %s\n%s\n[rc %d]\n" % (" ".join(str(a) for a in argv), text, rc))
    return rc, text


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
    Each is None when it does not exist."""
    found = {"linux": None, "macos": None, "gate_tag": None}
    core = "mojolearn_core-%s-" % version
    linux = []
    r = release_of(version)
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
    rc, text = sh(["gh", *argv], log)
    if rc != 0:
        raise Red("gh %s failed (rc %d): %s" % (" ".join(argv[:3]), rc, tail(text)))
    try:
        return json.loads(text) if text.strip() else None
    except ValueError:
        raise Red("gh %s printed no JSON: %s" % (" ".join(argv[:3]), tail(text)))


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
        "release-provenance.yml": {"publish", "candidate_tag", "manifest_sha256"},
        "published-check.yml": {"version", "candidate_tag"},
        VS.WORKFLOW: smoke,
        "matlab-toolbox.yml": {"tag", "trial"},
        "apple-release-build.yml": {"commit"},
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


def not_acquired(jobs, annotations):
    """The names of the jobs of a run that ended without a runner (NOT_ACQUIRED in their annotations: GitHub cancelled a
    macOS job for runner capacity), given `gh run view --json jobs`'s jobs and {job id: [annotation messages]}."""
    out = []
    for j in jobs or []:
        if j.get("conclusion") in ("success", "skipped", None):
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
    return "%d environments: %s" % (len(want), ", ".join(want))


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
    import tomllib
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
    source = RC.read_versions()["source"]
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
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


#: the install checks on this Mac: language -> (heavy, the commands one of which must be on PATH)
INSTALL = {
    "mojo": (True, ()), "rust": (True, ("cargo",)), "julia": (True, ("julia",)), "r": (True, ("R",)),
    "lean": (True, ("lake",)), "go": (True, ("go",)), "brew": (True, ("brew",)),
    "python": (False, ("python3",)), "cpp": (False, ("cmake",)), "matlab": (False, ("octave", "matlab")),
}


def install_unit(lang):
    def fn(ctx, log):
        if sys.platform != "darwin":
            raise NotHere("the rehearsal's install checks are the Mac's (the Linux build runs them on the CPU box)")
        tools = INSTALL[lang][1]
        if lang == "mojo":
            if not (ROOT / ".pixi" / "envs" / "default" / "bin" / "mojo").exists():
                raise NotHere("no pixi Mojo in this checkout (pixi install)")
        elif not any(shutil.which(t) for t in tools):
            raise NotHere("no %s on PATH" % " or ".join(tools))
        mac = ctx.inputs.get("macos")
        if not mac:
            raise Red("no macOS wheels and native archives of %s (the release's build-macos makes dist/macos and "
                      "native/macos)" % ctx.version)
        dist, native, _commit = mac
        res = ctx.out / "install" / lang
        if res.exists():
            shutil.rmtree(res)
        env = dict(os.environ, INSTALL_DIST=str(dist), INSTALL_NATIVE=str(native), MOJOLEARN_RESULTS_DIR=str(res))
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
    if hasattr(RC.Release, "gate_env"):
        r = release_of(ctx.version)
        if r:
            return list(r.gate_env(vendor))
    return ["CAPI_CANDIDATE_TAG=" + (ctx.inputs.get("gate_tag") or "gate-inputs-rehearsal"),
            "CORE_COLUMNS=cuda,ptx", "CORE_THEN_GATE=1", "CAPI_INSTALL_LINKED=1", "CAPI_FAST_CHECKS=" + ctx.commit]


@unit("gate-dry-submit", LIGHT)
def u_gate_dry(ctx, log):
    """PROVES: the GPU gates' submit resolves from a clean worktree of HEAD, as tools/release_capi.py gate() makes one:
    the box scripts parse, the release-job rule says whether the release checks' files are staged, every file the
    staging lists has its pin in that worktree's bench/results/dataset_store/manifest.tsv (0.9.1: a lean release
    worktree had none), and tools/ops/job_preflight.sh (the box's submit-time check) passes when run here. No box is
    rented, synced or contacted. ONLY THE RELEASE: the staging's downloads on the box and the job itself."""
    tree = ctx.out / "gate-tree"
    sh(["git", "worktree", "prune"], log)
    if tree.exists():
        sh(["git", "worktree", "remove", "--force", tree], log)
        shutil.rmtree(tree, ignore_errors=True)
    rc, text = sh(["git", "worktree", "add", "--detach", tree, ctx.commit], log)
    if rc != 0:
        raise Red("git worktree add of %s failed: %s" % (ctx.commit[:12], tail(text)))
    env = {k: v for k, v in os.environ.items() if k != "MOJOLEARN_DATASET_MANIFEST"}
    try:
        problems = []
        for script in (RC.COLUMN_JOB, "tools/ops/capi_gpu_gate_job.sh", "tools/ops/core_verify_column.sh",
                       "tools/ops/install_checks.sh", "tools/ops/job_preflight.sh"):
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
    with open(log, "a") as fh, contextlib.redirect_stdout(fh):
        try:
            token = VS.dispatch(dist, ref=branch, commit=commit, release=ctx.version)
        except SystemExit as e:
            raise Red("not dispatched: %s" % e)
    start = time.time()
    while True:
        try:
            state, line = VS.smoke_verdict(ctx.version, commit, token, RC.REPO)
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
    builds, the forms tests on both platforms, the packaging and the toolbox's install. A macOS job GitHub cancelled
    for runner capacity (annotation "The job was not acquired by Runner") is rerun, at most twice; any other red is red.
    ONLY THE RELEASE: the run on the frozen commit's own gate-inputs tag, whose result is the publish gate's mltbx row
    (a trial's result is marked trial and refused there)."""
    branch = ctx.need_branch()
    tag = ctx.inputs.get("gate_tag")
    if not tag:
        raise Red("no gate-inputs tag of %s (the release's candidate step stages it)" % ctx.version)
    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=30)
    rc, text = sh(["gh", "workflow", "run", "matlab-toolbox.yml", "--repo", RC.REPO, "--ref", branch,
                   "-f", "tag=" + tag, "-f", "trial=true"], log)
    if rc != 0:
        raise Red("not dispatched: %s" % tail(text))
    run_id, start, reruns = None, time.time(), 0
    while run_id is None:
        runs = gh_json(["run", "list", "--repo", RC.REPO, "--workflow", "matlab-toolbox.yml", "--branch", branch,
                        "--event", "workflow_dispatch", "--limit", "10", "--json", "databaseId,createdAt,displayTitle"],
                       log) or []
        mine = [r for r in runs if (r.get("displayTitle") or "").startswith("matlab-toolbox TRIAL %s" % tag)
                and dt.datetime.fromisoformat(r["createdAt"].replace("Z", "+00:00")) >= since]
        if mine:
            run_id = str(max(mine, key=lambda r: r["createdAt"])["databaseId"])
        elif time.time() - start > 600:
            raise Red("the dispatched trial never appeared in the run list")
        else:
            time.sleep(15)
    while True:
        view = gh_json(["run", "view", run_id, "--repo", RC.REPO, "--json", "status,conclusion,attempt,jobs,url"], log)
        if view.get("status") != "completed":
            if time.time() - start > limit:
                raise Red("run %s not done after %ds" % (run_id, limit))
            time.sleep(poll)
            continue
        if view.get("conclusion") == "success":
            return "run %s green (attempt %s; %d runner reruns)" % (run_id, view.get("attempt"), reruns)
        jobs = view.get("jobs") or []
        notes = {}
        for j in jobs:
            if j.get("conclusion") not in ("success", "skipped"):
                got = gh_json(["api", "repos/%s/check-runs/%s/annotations" % (RC.REPO, j.get("databaseId"))], log) or []
                notes[j.get("databaseId")] = [a.get("message") for a in got]
        idle = not_acquired(jobs, notes)
        others = [j.get("name") for j in jobs if j.get("conclusion") not in ("success", "skipped")
                  and (j.get("name") or str(j.get("databaseId"))) not in idle]
        if idle and not others and reruns < MATLAB_RERUNS:
            reruns += 1
            rc, text = sh(["gh", "run", "rerun", run_id, "--failed", "--repo", RC.REPO], log)
            if rc != 0:
                raise Red("rerun of run %s (no runner for %s) failed: %s" % (run_id, ", ".join(idle), tail(text)))
            time.sleep(poll)
            continue
        failed = ["%s: %s" % (j.get("name"), s.get("name")) for j in jobs for s in j.get("steps") or []
                  if s.get("conclusion") == "failure"]
        raise Red("run %s %s: %s%s" % (run_id, view.get("conclusion"), "; ".join(failed[:6]) or "no failed step named",
                                      ("; no runner for %s" % ", ".join(idle)) if idle else ""))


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
    version = args.version or RC.read_versions()["source"]
    if not RC.VERSION_RE.match(version):
        ap.error("version %r is not a release version" % version)
    commit = RC.git("rev-parse", "HEAD")
    branch = RC.git("rev-parse", "--abbrev-ref", "HEAD")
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
