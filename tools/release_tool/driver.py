# SPDX-License-Identifier: Apache-2.0
"""The release as one object, its order of steps, the preflight and the command line (tools/release_tool/; the command
is tools/release_capi.py, which only calls main here).

Release is the parts put together: State (the state file, the frozen tree), Carry (the keys and what a freeze may take
from an earlier one), Freeze, BuildLinux, BuildMacos, Staging (the gates' inputs, the candidate, the uploads, the
toolbox), CpuRunners (the CPU columns on GitHub's free runners), Evidence (what a gate leaves), Gates, Publication, and
Driver (the order below). A step is the method
step_<name> of whichever part holds it; go() runs them in the order of STEPS (base.py), marks each done, owed or
failed with its kind, and stops where a later step could not be right.
"""

from .base import *  # noqa: F401,F403
from .state import State
from .carry import Carry
from .freeze import Freeze
from .build_linux import BuildLinux
from .build_macos import BuildMacos
from .candidate import ASSETS_WORKFLOW, Staging
from .cpu_runners import CpuRunners
from .evidence import Evidence
from .gates import Gates
from .publication import Publication
from .tail import TAIL_STAGES, Tail
from .channels import Channels
from .unchanged import Unchanged


class Driver:
    def go(self):
        order = STEPS if not self.args.only else tuple(s for s in STEPS if s in self.args.only.split(","))
        if getattr(self.args, "status", False):
            # WHERE THE RELEASE STANDS (status.py): reads the state, runs and changes nothing
            for line in STATUS.lines(self):
                print(line)
            return 0
        # --redo <step>: its record is dropped and nothing is carried for it (every part of it runs). --retry <step>
        # (lane w506): its record is dropped and THE CARRY stands: the step is submitted again with unchanged inputs and
        # runs only what is not carried. The answer to an infrastructure failure (a box that died, a fetch that failed,
        # a runner GitHub did not give): never a re-freeze
        retry = [s for s in (getattr(self.args, "retry", "") or "").split(",") if s]
        for s in (self.args.redo.split(",") if self.args.redo else []) + retry:
            self.state["steps"].pop(s, None)
        self.save()
        if self.args.plan:
            for s in STEPS:
                st = self.state["steps"].get(s) or {}
                print("%-17s %-6s %s" % (s, st.get("status", "owed"), st.get("line", "")))
            for line in self.carry_plan():
                print(line)
            print("\nTHE PREFLIGHT (preflight: each step's preconditions here, nothing run):")
            for s, ok, line in preflight(self.version, self.fast_pass_asked, bool(getattr(self.args, "crates", False))):
                print("  %-17s %-4s %s" % (s, "ok" if ok else "RED", line))
            # THE COST of what is left (lane w506): the machine, the time of earlier runs, what overlaps
            for line in STATUS.cost_lines(self):
                print(line)
            # AN UNCHANGED RELEASE, as a proof that can fail (unchanged.py): 0 all carried, 1 a count is not zero, 2
            # a count is not known yet
            if getattr(self.args, "expect_unchanged", False):
                return self.expect_unchanged()
            return 0
        bad = 0
        # AUDIT cicd-eval (2026-12-10): publish, published and record are done FOR ONE --publish target. They were done
        # for any: a `--publish testpypi` run marked them done (published and record as "skipped (not published to
        # PyPI)"), so the later `--publish pypi` run skipped the PyPI upload, the published check and the evidence set.
        # Done for PyPI is done for every later run (a rerun without --publish never redoes or overwrites it)
        by_target = ("publish", "published", "record")
        for s in order:
            rec = (self.state["steps"].get(s) or {}).get("publish")
            # the crates step done as "skipped (no --crates)" is not done for a later run that asks for the crates
            asked = (s == "crates" and getattr(self.args, "crates", False)
                     and self.crates_published() != list(CRATES))
            # (lane w505) a fast-pass step done as "skipped (no --fast-pass)" runs when a later run asks for it before
            # the freeze
            asked = asked or (s == "fast-pass" and self.fast_pass_asked and not self.commit
                              and (self.state.get("fast_pass") or {}).get("status") != "green")
            if self.done(s) and not asked and (s not in by_target or rec == "pypi"
                                               or rec == (self.args.publish or None)):
                print("== %s: done (%s)" % (s, self.state["steps"][s]["line"]))
                continue
            needs_commit = s not in PRE_FREEZE
            if needs_commit and not self.commit:
                print("== %s: owed (not frozen)" % s)
                continue
            # THE PREFLIGHT (lane w505), once, before the first step that submits anything for a freeze (the fast pass
            # when asked: its CPU job is the release run; else freeze-commit)
            if s in ("fast-pass", "freeze-commit") and (s == "freeze-commit" or self.fast_pass_asked) \
                    and (not self.commit or getattr(self.args, "refreeze", False)) \
                    and not getattr(self, "_preflighted", False):
                if not self.preflight_ok(s):
                    bad = 1
                    break
                self._preflighted = True
            try:
                if needs_commit and self.uses_tree:
                    # THE FROZEN TREE (lane w501): every step after the freeze reads and writes a clean worktree of
                    # exactly the frozen commit (made once, then reused)
                    self.ensure_tree()
                line = getattr(self, "step_" + s.replace("-", "_"))()
                prev = self.state["steps"].get(s) or {}
                kept = {k: v for k, v in prev.items() if k in KEPT}
                if s in by_target:
                    kept["publish"] = self.args.publish or None
                self.mark(s, "done", line, **kept)
                print("== %s: done (%s)" % (s, line))
            except Owed as e:
                prev = self.state["steps"].get(s) or {}
                self.mark(s, "owed", str(e), **{k: v for k, v in prev.items() if k in KEPT})
                print("== %s: %s (%s)" % (s, STATUS.state_of(self.state["steps"][s])[0].lower(), e))
                if s == "publish":
                    # No published checks, crate uploads or version tags until publication succeeds.
                    bad = 1
                    break
            except Failed as e:
                prev = self.state["steps"].get(s) or {}
                kind = STATUS.kind_of("failed", str(e), getattr(e, "kind", ""))
                self.mark(s, "failed", str(e), kind=kind, **{k: v for k, v in prev.items() if k in KEPT})
                print("== %s: FAILED [%s] (%s)%s" % (s, kind, e, ("; the inputs are unchanged: `--retry %s` runs it again, "
                                                                  "nothing is re-frozen" % s) if kind == "infrastructure" else ""))
                bad = 1
                if s in PRE_FREEZE or s in ("candidate", "publish", "published"):
                    break
            finally:
                # THE KEPT TABLE (state.table_keep): whatever the step wrote into the frozen tree's evidence table is
                # kept beside the release's state, also when the step ended owed or failed after writing a part
                if needs_commit and self.uses_tree and self.commit:
                    try:
                        self.table_keep()
                    except OSError as e:
                        print("== %s: the evidence table could not be kept beside the state (%s)" % (s, e))
        return bad

    def preflight_ok(self, step):
        """THE PREFLIGHT before a freeze (lane w505): every step's preconditions on this machine (preflight); a red row
        marks STEP (the first that would submit something) failed, naming each, and nothing is frozen, built or
        submitted. True when all pass."""
        rows = preflight(self.version, self.fast_pass_asked, bool(getattr(self.args, "crates", False)))
        bad = ["%s: %s" % (s, line) for s, ok, line in rows if not ok]
        if bad:
            prev = self.state["steps"].get(step) or {}
            self.mark(step, "failed", "the preflight: " + "; ".join(bad), kind="dependency",
                      **{k: v for k, v in prev.items() if k in KEPT})
            print("== %s: FAILED (the preflight: %s)" % (step, "; ".join(bad)))
            return False
        return True


class Release(Driver, Unchanged, Tail, Channels, Publication, Gates, Evidence, CpuRunners, Staging, BuildMacos,
              BuildLinux, Freeze, Carry, State):
    """One release of one version: its state, and every step as a method (the module note)."""


class Candidate(Release):
    """`release candidate --commit <sha>`: a measurement build (wheels of a commit), never a release candidate: it
    runs build-linux only, in its own state directory, and touches no tag, no main and no index. (Its native-checks
    step went with tools/release_native_checks.py: a commit's checks are the `affected` tier,
    tools/cpu_central.sh check <sha>, and the release's are the release tier the freeze gates.)"""

    #: (lane w501) a measurement build works in the checkout: it has no freeze, no freeze branch and no frozen tree
    uses_tree = False
    #: what the parts ask instead of the class (no release version's records, the release-only workflows not sent)
    measurement_build = True

    def __init__(self, args):
        super().__init__(args)
        self.dir = EVIDENCE / "measurement-builds" / args.commit[:12]
        self.state_path = self.dir / "capi-state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.is_file() else {"steps": {}}
        self.state["commit"] = args.commit
        self.version = read_versions()["adapter"]

    # (its step_build_linux, which dispatched verify-smoke.yml and adapter-tests.yml for every measurement build, is
    # gone: both are release-only, Release.dispatch_release_workflows; lane w13-ci, 2026-12-12)


def preflight(version, fast_pass=False, crates=False):
    """THE RELEASE TOOL'S PREFLIGHT (lane w505, w502's NEED 1): [(step, ok, line)] for every step of STEPS, each step's
    own preconditions on this machine read WITHOUT running the step (no box, no build, no GitHub write, no network but
    nothing: files, PATH, the checkout's git refs). tools/release_rehearsal.py's unit release-tool-preflight calls it
    and the release runs it once before freeze-commit (go()): a red row stops the freeze, before anything is built.
    The rehearsal's own units prove what needs GitHub or credentials (gh-auth, workflows, pypi-environments,
    cargo-credential, r2-access, box-keys): the two never check one thing twice. PARALLEL PLAN: one thread a step
    (each reads a few files)."""
    def need(paths):
        return [p for p in paths if not (ROOT / p).exists()]

    def row(step):
        try:
            if step == "freeze-version":
                if not VERSION_RE.match(version):
                    return False, "%s is not a release version (0.9.2, 0.9.2rc1)" % version
                return True, "the Go module's tag would be %s" % go_module_tag(version)
            if step == "freeze-changelog":
                text = (ROOT / "CHANGELOG.md").read_text() if (ROOT / "CHANGELOG.md").is_file() else ""
                ok = bool(re.search(r"^## %s\b" % re.escape(version), text, re.M))
                return ok, "CHANGELOG.md %s `## %s`" % ("has" if ok else "has no", version)
            if step == "fast-pass":
                missing = need([FAST_PASS_TOOL, "tools/nvidia_central.sh", "tools/do_amd_steward.sh"])
                if missing:
                    return False, "missing %s" % ", ".join(missing)
                return True, ("asked: the NVIDIA pod and the AMD droplet must be up before the run (it rents nothing)"
                              if fast_pass else "not asked (--fast-pass)")
            if step == "freeze-commit":
                branch = git("rev-parse", "--abbrev-ref", "HEAD", check=False)
                if branch in ("", "HEAD"):
                    return False, "the checkout is on a detached HEAD: freeze-commit pushes HEAD to its branch (check " \
                                  "out the integration branch)"
                if branch == "main":
                    return False, "the checkout is on main: a freeze works from the integration branch (AGENTS.md " \
                                  "\"Main moves only to a commit whose CPU run is green\")"
                return True, "on branch %s; tools/cpu_central.sh check <sha> release%s" % (
                    branch, " --fast-pass" if fast_pass else "")
            if step in ("build-linux", "stage-linux"):
                missing = need(["tools/cpu_central.sh", "tools/column_records.py", "tools/box_persist.py"])
                missing += [] if shutil.which("gh") else ["gh on PATH"]
                return not missing, ("missing %s" % ", ".join(missing)) if missing else "the CPU box tools and gh"
            if step in ("gate-nvidia", "gate-amd"):
                tool = "tools/nvidia_central.sh" if step == "gate-nvidia" else "tools/do_amd_steward.sh"
                missing = need([tool, COLUMN_JOB, GATE_JOB, "tools/ops/core_verify_column.sh", "tools/ops/patched_tree.sh",
                                "bench/results/dataset_store/manifest.tsv"])
                return not missing, ("missing %s" % ", ".join(missing)) if missing else "%s, %s, %s" % (
                    tool, COLUMN_JOB, GATE_JOB)
            if step == "build-macos":
                if sys.platform != "darwin":
                    return False, "the Apple libraries are built on this Mac only (%s is not macOS)" % sys.platform
                missing = need([APPLE_BUILD, "tools/ops/native_archive.py", "tools/ops/capi_wheel.py",
                                "tools/ops/package_parts.py", "tools/ops/cli_program.py"])
                return not missing, ("missing %s" % ", ".join(missing)) if missing else \
                    "%s in the background (its own worktree, its unit store)" % APPLE_BUILD
            if step == "audit":
                return (ROOT / "tools/ops/capi_wheel.py").is_file(), "tools/ops/capi_wheel.py audit"
            if step == "candidate":
                missing = need([".github/workflows/" + ASSETS_WORKFLOW, "tools/ops/release_assets_upload.sh"])
                missing += [] if shutil.which("gh") else ["gh on PATH"]
                return not missing, ("missing %s" % ", ".join(missing)) if missing else \
                    "gh; %s sends what is already off this Mac" % ASSETS_WORKFLOW
            if step == "toolbox":
                wf = ROOT / ".github" / "workflows" / TOOLBOX_WORKFLOW
                text = wf.read_text() if wf.is_file() else ""
                ok = bool(re.search(r"^\s+token:\s*$", text, re.M)) and "inputs.token" in text
                return ok, "%s %s the input `token` in its run-name" % (TOOLBOX_WORKFLOW, "takes" if ok else
                                                                       "does not take")
            if step == "cpu-runners":
                # (lane w525) the CPU columns on GitHub's free runners: the workflow takes every input the step passes,
                # the token in its run-name (GitHub dispatches it only from the default branch: the rehearsal's
                # `workflows` unit proves that part)
                wf = ROOT / ".github" / "workflows" / CPU_COLUMN_WORKFLOW
                text = wf.read_text() if wf.is_file() else ""
                missing = [k for k in CPU_COLUMN_INPUTS if not re.search(r"^\s+%s:\s*$" % k, text, re.M)]
                missing += [] if "inputs.token" in text else ["the token in its run-name"]
                missing += [] if shutil.which("gh") else ["gh on PATH"]
                return not missing, ("%s: missing %s" % (CPU_COLUMN_WORKFLOW, ", ".join(missing))) if missing else \
                    "%s for %s" % (CPU_COLUMN_WORKFLOW, ", ".join(CW.RT.runner_columns()) or "no column")
            if step == "smoke-macos":
                if sys.platform != "darwin":
                    return False, "smoke-macos runs on this Mac (%s is not macOS)" % sys.platform
                missing = need(["tools/mac_slot.py", "tools/ops/install_checks.sh"])
                missing += [] if shutil.which("brew") else ["brew on PATH (the brew row)"]
                return not missing, ("missing %s" % ", ".join(missing)) if missing else "the Metal lock, brew"
            if step == "admit":
                return ADMIT_TOOL.is_file(), str(ADMIT_TOOL.relative_to(ROOT))
            if step in ("publish", "published"):
                wf = "release-provenance.yml" if step == "publish" else "published-check.yml"
                ok = (ROOT / ".github" / "workflows" / wf).is_file()
                return ok, ".github/workflows/%s %s" % (wf, "present" if ok else "missing")
            if step == "crates":
                if not crates:
                    return True, "not asked (--crates)"
                where = cargo_credential_source()
                ok = bool(where) and bool(shutil.which("cargo"))
                return ok, "cargo %s; credential: %s" % ("on PATH" if shutil.which("cargo") else "not on PATH",
                                                         where or "none")
            if step == "record":
                return True, "tags v%s and %s; main fast-forwarded to the evidence commit (move_main)" % (
                    version, go_module_tag(version))
            return False, "no preflight for %s" % step
        except (Failed, OSError, ValueError, subprocess.CalledProcessError) as e:
            return False, str(e)[:300]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(STEPS), os.cpu_count() or 1))) as pool:
        rows = list(pool.map(row, STEPS))
    return [(s, bool(ok), line) for s, (ok, line) in zip(STEPS, rows)]


def main(argv=None, doc=""):
    """The command (tools/release_capi.py passes its own module note as DOC: the help text)."""
    argv = sys.argv[1:] if argv is None else list(argv)
    doc = doc or __doc__
    if CW.RS.value() == CW.RS.EXPERIMENT:
        # (tools/ops/runtime_supplied.py) its wheels fail the release's audit; refused here before anything is built. The
        # switch at `release` ships the same files in a release: build-linux hands it to the box job, and the macOS pack
        # and the audit read it from this process's environment
        raise SystemExit("release: REFUSING: %s=1 is an experiment build's switch, never a release's: unset it (the "
                         "experiment is tools/cpu_central.sh build --runtime-as-supplied), or set it to %s to release the "
                         "runtime libraries as supplied" % (CW.RS.SWITCH, CW.RS.RELEASE))
    if argv[:1] == ["candidate"]:
        ap = argparse.ArgumentParser(prog="release candidate")
        ap.add_argument("--commit", required=True)
        ap.add_argument("--modes", default="")
        ap.add_argument("--redo", default="")
        args = ap.parse_args(argv[1:])
        args.commit = git("rev-parse", "--verify", args.commit + "^{commit}")
        args.version, args.only, args.plan, args.publish, args.macos_libs, args.refreeze, args.record_all = (
            "", "build-linux", False, None, "", False, False)
        args.crates = False   # a measurement build never publishes crates (and runs build-linux only)
        args.fast_pass = False   # (lane w505) nor runs the pre-freeze fast pass
        return Candidate(args).go()
    if argv[:1] == ["tail"]:
        # ONE STAGE OF THE TAIL, ON A RUNNER (tail.py tail_stage; .github/workflows/release-tail.yml): the state is the
        # one restored under MOJOLEARN_EVIDENCE_ROOT, the steps are this tool's own
        ap = argparse.ArgumentParser(prog="release tail")
        ap.add_argument("stage", choices=TAIL_STAGES)
        ap.add_argument("--version", required=True)
        ap.add_argument("--crates", action="store_true")
        args = ap.parse_args(argv[1:])
        if not VERSION_RE.match(args.version):
            ap.error("version must look like 0.9.2 (or 0.9.2a1)")
        args.only, args.redo, args.retry, args.plan, args.status, args.publish = "", "", "", False, False, "pypi"
        args.macos_libs, args.modes, args.refreeze, args.retool, args.record_all = "", "", False, False, False
        args.fast_pass, args.toolbox_linux_only, args.tail, args.channels = False, False, False, ""
        try:
            return Release(args).tail_stage(args.stage)
        except (Owed, Failed) as e:
            print("== %s: FAILED (%s)" % (args.stage, e))
            return 1
    ap = argparse.ArgumentParser(description=doc.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=doc)
    ap.add_argument("version")
    ap.add_argument("--plan", action="store_true", help="the steps and their state; runs nothing")
    ap.add_argument("--publish", choices=("testpypi", "pypi"))
    ap.add_argument("--crates", action="store_true",
                    help="with --publish pypi and CARGO_REGISTRY_TOKEN set: publish the Rust crates to crates.io "
                         "(permanent; docs/release/RUST.md)")
    ap.add_argument("--tail", action="store_true",
                    help="with --publish pypi: after the release gate and the sealed candidate, hand PyPI, the "
                         "published check, the crates and the record to GitHub in one dispatch "
                         "(.github/workflows/release-tail.yml); a rerun reads it")
    ap.add_argument("--hold", default="",
                    help="comma list of channels to hold back when their readiness is red (pypi, crates, go, lean, "
                         "matlab, homebrew, julia, r): exactly those are left out, the rest go; --status says which "
                         "are held and why")
    ap.add_argument("--expect-unchanged", action="store_true",
                    help="with --plan: exit non-zero unless the plan of this freeze is all carried: 0 units compiled, "
                         "0 verify lanes, 0 fast checks, 0 device checks, 0 box jobs, uploads skipped by sha256")
    ap.add_argument("--channels", default="",
                    help="with --tail: comma list of the channels the tail also publishes after the record "
                         "(homebrew, julia, r: R-universe and the CRAN tarball); each needs its repository secret")
    ap.add_argument("--metal-devices", action="store_true",
                    help="smoke-macos also runs the release checks on this Mac's GPU and writes the Metal device table "
                         "(the publish gate then reads it; without this the Apple column is gated by the core verify)")
    ap.add_argument("--only", default="", help="comma list of steps to run")
    ap.add_argument("--redo", default="", help="comma list of steps whose record is discarded first")
    ap.add_argument("--retry", default="",
                    help="comma list of steps to submit again with unchanged inputs (after an infrastructure failure): "
                         "what is carried stays carried, nothing is re-frozen")
    ap.add_argument("--status", action="store_true",
                    help="where the release stands, by device and part (tools/release_tool/status.py); runs nothing")
    ap.add_argument("--refreeze", action="store_true", help="move the frozen commit to HEAD")
    ap.add_argument("--retool", action="store_true",
                    help="move the checks commit to HEAD and keep the frozen bytes: for a commit that changes only "
                         "check programs, the release tool, gate scripts or documents (refused, naming the paths, "
                         "when it changes an input of a shipped file: that is --refreeze)")
    ap.add_argument("--macos-libs", default="", help="the Apple core libraries of the frozen commit")
    ap.add_argument("--modes", default="", help="identical,fast (default both)")
    # lane changed-only (2026-12-10; AGENTS.md part 4: changed-only is the default, a full record the flag)
    ap.add_argument("--record-all", action="store_true",
                    help="every unit of every column runs (no unit taken from a prior record)")
    # lane w505: the pre-freeze GPU fast pass (the orchestrator brings the NVIDIA pod and the AMD droplet up first)
    ap.add_argument("--fast-pass", action="store_true",
                    help="before the freeze, run the fast checks on the NVIDIA pod and the AMD droplet that are up "
                         "(tools/ops/fast_pass.sh; rents nothing): a fast failure stops the freeze")
    # (audit w505a) the orchestrator's explicit word to take a toolbox whose macOS jobs did not pass (Linux only)
    ap.add_argument("--toolbox-linux-only", action="store_true",
                    help="accept a MATLAB toolbox run whose macOS jobs failed or were never run (the toolbox then "
                         "carries Linux only; said in the toolbox step's record)")
    args = ap.parse_args(argv)
    if not VERSION_RE.match(args.version):
        ap.error("version must look like 0.9.2 (or 0.9.2a1)")
    r = Release(args)
    if args.refreeze:
        # the old freeze set aside (refreeze); THE CARRY stays: a later freeze takes its green parts by their keys
        r.refreeze()
    if getattr(args, "retool", False) and not args.refreeze and not args.plan and not args.status:
        # THE CHECKS COMMIT moves (freeze.retool): owed while the release run of the new commit runs on the CPU box
        try:
            print("== retool: %s" % r.retool())
        except Owed as e:
            print("== retool: waiting (%s)" % e)
            return 1
        except Failed as e:
            print("== retool: FAILED (%s)" % e)
            return 1
    # Only a real release on the maintainer's machine. Keep inbox data out of the evidence and CI.
    selected = args.only.split(",") if args.only else STEPS
    starting = "freeze-commit" in selected and not r.commit
    publishing = "publish" in selected and args.publish
    if (starting or publishing) and not args.plan and not args.status and not os.environ.get("CI") and REPO == security_inbox.REPO:
        security_inbox.release_notice()
    return r.go()
