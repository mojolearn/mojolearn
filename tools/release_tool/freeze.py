# SPDX-License-Identifier: Apache-2.0
"""The steps before a commit is frozen (tools/release_tool/; the command is tools/release_capi.py).

  freeze-version    every place that states the version says <version> (capi/VERSION.txt, the API manifest, each
                    adapter's constants, the Rust / Julia / R / C++ manifests: tools/ops/check_versions.py); otherwise
                    the source is edited and the generators run
  freeze-changelog  CHANGELOG.md has `## <version>` (the prose is the releaser's)
  fast-pass         OPTIONAL (--fast-pass; tools/ops/fast_pass.sh): the fast checks on the NVIDIA pod and the AMD
                    droplet that are up, at the commit about to be frozen. It FINDS a fast failure before the freeze;
                    its rows never count at a gate (it runs beside the check job's library directory, never the bytes a
                    wheel ships). Its CPU job is the release run itself, submitted with --fast-pass
  freeze-commit     the version files committed and pushed to the checkout's branch, THE INTEGRATION BRANCH (AGENTS.md
                    "Main moves only to a commit whose CPU run is green"); then THE RELEASE GATE: HEAD is frozen only
                    when THE EVIDENCE TABLE (docs/tests/latest/verdicts.tsv, tools/ops/verdict_table.py release_gate)
                    is of exactly HEAD with every native check of the CPU column, the C program's replay, the nine
                    languages' forms rows and every unit's verify on the CPU passed. Without it the release run is
                    submitted once on the CPU box (tools/cpu_central.sh check HEAD release: only the stale or missing
                    rows really run) and read on a rerun. The forms and the deliberate-mistake check run on this
                    machine. No waiver flag. The freeze branch release/<version>-frozen-<sha10> is pushed
"""

from .base import *  # noqa: F401,F403


class Freeze:
    # ---- freeze
    def step_freeze_version(self):
        # the Go module's tag (made by record, after publication) is refused here, before anything, when the version
        # cannot be one (a v2 needs a new module path)
        go_module_tag(self.version)
        logs = self.dir / "logs"
        if not self.commit:
            # audit w591a: THE SEAL OF THE VERIFY'S DATA FILES (tools/ops/gen_verify_table.py SEAL_MODULE): the index's
            # sha256 compiled into the front as core/verify_seal.mojo, so the shipped verify refuses tables changed
            # after the release; committed with the version files (commit_version: src/core/ is the freeze's)
            run([PY, "tools/ops/gen_verify_table.py", "--seal"], logs / "gen_verify_table_seal.log")
        v = read_versions()
        # every other place that states the version (each adapter's generated constants, the Rust / Julia / R / C++
        # package manifests): tools/ops/check_versions.py (lane leftovers-tools audit, 2026-12-09)
        if v == {"source": self.version, "manifest": self.version, "adapter": self.version} and \
                run([PY, "tools/ops/check_versions.py"], logs / "check_versions.log", check=False) == 0:
            return "every version source says %s" % self.version
        if self.commit:
            raise Failed("frozen at %s but the versions say %s (%s; --refreeze after fixing)" % (
                self.commit[:12], v, logs / "check_versions.log"))
        vf = version_file()
        vf.write_text(self.version + "\n")
        run([PY, "tools/ops/gen_member_schema.py"], logs / "gen_member_schema.log")
        run([PY, "tools/ops/gen_adapters.py", "--lang", "all"], logs / "gen_adapters.log")
        run([PY, "tools/ops/check_versions.py", "--write"], logs / "check_versions.log")
        # (audit w591a) sealed again after the schema generators, whose outputs the verify's index is generated from
        run([PY, "tools/ops/gen_verify_table.py", "--seal"], logs / "gen_verify_table_seal.log")
        v = read_versions()
        if set(v.values()) != {self.version}:
            raise Failed("after the generators the versions say %s" % v)
        return "version %s written (%s), every adapter regenerated, the package manifests set" % (
            self.version, vf.relative_to(ROOT))

    def step_freeze_changelog(self):
        text = (ROOT / "CHANGELOG.md").read_text() if (ROOT / "CHANGELOG.md").is_file() else ""
        if not re.search(r"^## %s\b" % re.escape(self.version), text, re.M):
            raise Failed("CHANGELOG.md has no `## %s` entry: the prose is the releaser's" % self.version)
        return "CHANGELOG.md has ## %s" % self.version

    def step_freeze_commit(self):
        if self.commit and not self.args.refreeze:
            return "frozen at %s" % self.commit
        head = self.commit_version()
        # (lane w505) THE FAST PASS, when asked, is green for exactly this commit before it is frozen
        if self.fast_pass_asked:
            got = (self.state.get("fast_pass") or {})
            if got.get("commit") != head or got.get("status") != "green":
                raise Owed("the fast pass of %s is not green yet (the fast-pass step; it was asked with --fast-pass)"
                           % head[:12])
        # THE RELEASE GATE: nothing is frozen without the release run's green record for exactly this commit
        line = self.release_tier(head, ("cpu",))
        # THE FREEZE BRANCH (lane w501): the ref this freeze's workflows are dispatched on and its evidence goes to
        branch = self.push_freeze_branch(head)
        self.state["commit"] = head
        self.save()
        return "frozen at %s (branch %s); %s" % (head, branch, line)

    def commit_version(self):
        """The commit to freeze: the version files freeze-version wrote, committed when they changed, and HEAD pushed to
        its branch (the integration branch: AGENTS.md "Main moves only to a commit whose CPU run is green"; a freeze
        needs the commit on a pushed branch, never on main). FAILS on any other change in the tree or a HEAD on no
        pushed branch. Returns HEAD. (lane w505: shared by fast-pass and freeze-commit, which freeze the same commit.)"""
        # (lane w11-release-gate) the release run's repository copy is written after the freeze and committed by the
        # record step: it is neither a change that stops the freeze nor part of the frozen commit
        # (git() strips its output, so the first line has lost its leading status blank: take the path as the text
        # after the status word, never by column)
        dirty = [line for line in git("status", "--porcelain", "--untracked-files=no").splitlines()
                 if not line.split(None, 1)[-1].startswith(LATEST_DIR + "/")]
        if dirty:
            changed = [line.split(None, 1)[-1] for line in dirty]
            allowed = {str(version_file().relative_to(ROOT)), "src/capi/mojolearn_api.json"}
            if any(not (c in allowed or c.startswith(("python_capi/", "r/", "julia/", "rust/", "go/", "cpp/",
                                                       "matlab/", "lean/", "src/mojo_api/", "src/cli/", "src/core/",
                                                       "src/capi/")))
                   for c in changed):
                raise Failed("the tree has changes the freeze did not make: %s" % ", ".join(changed[:8]))
            git("add", "-u", "--", ".", ":(exclude)%s" % LATEST_DIR)
            git("commit", "-q", "-m", "Release %s: version" % self.version)
        git("push", "-q", "origin", "HEAD")
        head = git("rev-parse", "HEAD")
        if not git("branch", "-r", "--contains", head):
            raise Failed("HEAD %s is not on any pushed branch" % head[:12])
        return head

    # ---- THE FAST PASS (lane w505; lane w503's tools/ops/fast_pass.sh): optional, before the freeze
    @property
    def fast_pass_asked(self):
        """--fast-pass: the fast checks run on the NVIDIA pod and the AMD droplet that are up, at the commit about to be
        frozen, before it is frozen. Never a rental: tools/ops/fast_pass.sh dies when a box is not up."""
        return bool(getattr(self.args, "fast_pass", False))

    def step_fast_pass(self):
        """THE PRE-FREEZE GPU FAST PASS (tools/ops/fast_pass.sh; 0.9.1 found three fast-check bugs at three gate rounds,
        each after a freeze). Only with --fast-pass (the orchestrator brings the NVIDIA pod and the AMD droplet up
        first; this step rents nothing). The commit is the one freeze-commit will freeze (commit_version); its CPU job
        is THE RELEASE RUN itself, submitted with --fast-pass (release_tier): it compiles the fast programs and packs the
        CPU box's library bytes per target, so no second CPU run is made. When it is green: `fast_pass.sh submit` for
        both vendors (NVIDIA queued, AMD held to its end by do_amd_steward.sh run), recorded; a rerun reads each
        (`fast_pass.sh read`), and the step is green only when every row of both is green. (lane w506) Its rows
        never count at a gate, neither as the gate's own table (fast_owed) nor as rows to carry: the pass runs beside the
        check job's library directory, never the bytes a wheel ships. It finds a failure before the freeze. A red pass
        FAILS the step and the freeze waits for a fix."""
        if not self.fast_pass_asked:
            return "skipped (no --fast-pass: the gates run the fast checks)"
        if self.commit and not getattr(self.args, "refreeze", False):
            return "frozen at %s: the pass is before a freeze" % self.commit[:12]
        head = self.commit_version()
        # (audit w505a) --redo fast-pass submits the pass again (a red read of the same jobs was read red for ever, and
        # the step's record, which --redo drops, never held the jobs: state["fast_pass"] does); once per run
        if "fast-pass" in self.redo_steps and not getattr(self, "_fast_pass_redone", False):
            self.state.pop("fast_pass", None)
            self.save()
            self._fast_pass_redone = True
        got = self.state.get("fast_pass") or {}
        if got.get("commit") == head and got.get("status") == "green":
            return got.get("line") or "green at %s" % head[:12]
        # its CPU job: the release run of HEAD, with --fast-pass (green before any GPU is asked)
        self.release_tier(head, ("cpu",))
        st = self.state.get("release_tier") or {}
        if st.get("commit") != head or not st.get("tag"):
            raise Failed("the release run of %s has no R2 tag for the pass to fetch (%s)" % (head[:12], st))
        logs = self.dir / "logs"
        if got.get("commit") != head or not got.get("jobs"):
            jobs = {}
            for vendor in GATE_COLUMNS:
                log = logs / ("fast-pass-%s-submit.log" % vendor)
                rc = run(["bash", FAST_PASS_TOOL, "submit", vendor, head, "--cpu-tag", st["tag"]], log, env=self.orch,
                         check=False)
                text = log.read_text(errors="replace") if log.is_file() else ""
                last = (text.strip().splitlines() or [""])[-1].strip()
                if rc != 0 or not re.fullmatch(r"[A-Za-z0-9._:-]+", last):
                    raise Failed("the fast pass on %s was not submitted (rc %d, %s): %s" % (
                        vendor, rc, log, " | ".join(text.strip().splitlines()[-3:])))
                jobs[vendor] = last
            self.state["fast_pass"] = dict(commit=head, cpu_tag=st["tag"], jobs=jobs, status="owed", at=now())
            self.save()
            raise Owed("the fast pass of %s submitted (%s); rerun to read it" % (
                head[:12], ", ".join("%s %s" % kv for kv in sorted(jobs.items()))))
        lines, owed = [], []
        for vendor, job in sorted(got["jobs"].items()):
            log = logs / ("fast-pass-%s-read.log" % vendor)
            rc = run(["bash", FAST_PASS_TOOL, "read", vendor, job], log, env=self.orch, check=False)
            text = log.read_text(errors="replace") if log.is_file() else ""
            if rc != 0 and re.search(r"no SUMMARY\.md yet|could not fetch", text):
                owed.append("%s %s" % (vendor, job))
                continue
            summary = re.search(r"^fast_pass: %s \S+_fast: (.*)$" % vendor, text, re.M)
            said = summary.group(1) if summary else ""
            # green: the read exited 0 (its rows written: every one green) and its SUMMARY line names no failed or
            # missing check (native_checks_report.py summary: `checks: N passed: N failed: N missing: N reused: N`)
            clean = bool(re.search(r"\bfailed: 0\b", said)) and bool(re.search(r"\bmissing: 0\b", said))
            if rc != 0 or not clean:
                raise Failed("the fast pass on %s (%s) is red (rc %d, %s): %s" % (
                    vendor, job, rc, log, said or " | ".join(text.strip().splitlines()[-3:])))
            lines.append("%s %s" % (vendor, said))
        if owed:
            raise Owed("the fast pass of %s is still running: %s" % (head[:12], ", ".join(owed)))
        got.update(status="green", line="green at %s: %s" % (head[:12], "; ".join(lines)))
        self.state["fast_pass"] = got
        self.save()
        return got["line"]

    # ---- THE RELEASE GATE (lane w11-release-gate; AGENTS.md "Test tiers": "Nothing publishes unless all of it is green
    # for the exact sha"). One gate, one record: THE EVIDENCE TABLE of exactly the commit (lane w26-evidence,
    # tools/ops/verdict_table.py release_gate). The release run carries every row proven at an earlier sha with the same
    # key and really runs the rest (its plan, printed first in the job log: rows run, carried, the estimated wall time);
    # its writer refuses a red, missing or stale-key row. It replaced the step native-checks
    # (tools/release_native_checks.py, deleted), which gated only the GitHub runners' native checks.
    def release_tier(self, head, columns):
        """The release run of HEAD, green: the evidence table read by verdict_table.release_gate for exactly HEAD and
        COLUMNS. No table of HEAD: the release run is submitted once (owed); a rerun reads its summary (owed while it
        runs), fetches the run, writes docs/tests/latest/ from it (verdict_table.write_latest) and gates. A red run or a
        table of another sha FAILS naming every missing or failed item. Returns the gate's line."""
        self.release_forms(head)
        ok, problems = VT.release_gate(ROOT, head, columns)
        if ok:
            return "evidence of %s green (%s/verdicts.tsv: every native check, the C program's replay with every " \
                   "case, the %d languages' forms, verify %s)" % (head[:12], LATEST_DIR, len(CT.FORMS_ADAPTERS),
                                                                  ",".join(columns))
        logs = self.dir / "logs"
        st = self.state.get("release_tier") or {}
        if st.get("commit") != head or not st.get("job"):
            # (lane w505) with --fast-pass the release run is also THE FAST PASS's CPU job: it compiles the fast
            # programs (every release run does) and packs the CPU box's library bytes per fast target beside them
            run(["bash", "tools/cpu_central.sh", "check", head, "release"]
                + (["--fast-pass"] if self.fast_pass_asked else []), logs / "release-tier-submit.log",
                env=self.orch)
            out = (logs / "release-tier-submit.log").read_text(errors="replace")
            job = re.search(r"\b(cpc\d+-\d+)\b", out)
            if not job:
                raise Failed("tools/cpu_central.sh check printed no job id (%s)" % (logs / "release-tier-submit.log"))
            tag = re.search(r"fetch --tag (\S+?)\)?[;\s]", out)
            self.state["release_tier"] = dict(commit=head, job=job.group(1),
                                              tag=tag.group(1) if tag else tag_of_job(job.group(1), "cpuchk"))
            self.save()
            raise Owed("no release run record of %s (%s); the release run is submitted as %s on the CPU box (its plan, "
                       "rows really run and carried with the estimated wall time: tools/cpu_central.sh log %s): rerun "
                       "the release to read it" % (head[:12], problems[0], job.group(1), job.group(1)))
        rc = run(["bash", "tools/cpu_central.sh", "summary", st["job"]], logs / "release-tier-summary.log",
                 env=self.orch, check=False)
        if rc == 2:
            text = (logs / "release-tier-summary.log").read_text(errors="replace")
            raise Owed("the release run %s of %s is still running (%s)" % (
                st["job"], head[:12], (text.strip().splitlines() or ["?"])[-1]))
        if not st.get("run"):
            st["tag"] = st.get("tag") or tag_of_job(st["job"], "cpuchk")
            if not st["tag"]:
                raise Failed("the release run %s has ended but its R2 tag is unknown (%s)" % (
                    st["job"], logs / "release-tier-submit.log"))
            dest = self.dir / "release-run" / head[:12]
            run([PY, "tools/box_persist.py", "fetch", "--tag", st["tag"], "--dest", dest, "--extract"],
                logs / "release-tier-fetch.log")
            ev = VT.find_evidence(dest)
            if ev is None or VT.read_keys(ev / "keys.tsv")[0].get("sha") != head:
                raise Failed("the fetched release run %s holds no evidence table of %s (%s)" % (st["job"], head[:12],
                                                                                                 dest))
            st["run"] = str(ev)
            self.state["release_tier"] = st
            self.save()
        rc, line = VT.write_latest(ROOT, Path(st["run"]))
        if rc != 0:
            raise Failed("the release run %s: %s" % (st["job"], line))
        ok, problems = VT.release_gate(ROOT, head, columns)
        if not ok:
            raise Failed("the release run %s of %s does not pass the gate (%s/verdicts.tsv; %d items): %s" % (
                st["job"], head[:12], LATEST_DIR, len(problems), "; ".join(problems[:15])
                + ("; and %d more" % (len(problems) - 15) if len(problems) > 15 else "")))
        return "release run %s of %s green (%s/verdicts.tsv: every native check, the C program's replay with every " \
               "case, the %d languages' forms, verify %s)" % (st["job"], head[:12], LATEST_DIR,
                                                              len(CT.FORMS_ADAPTERS), ",".join(columns))

    def release_forms(self, head):
        """THE FORMS ROWS of HEAD (tools/ops/verdict_table.py forms_gate). Each language adapter's forms test runs over
        the stub library on this machine, never on the box: when a row is missing, red or stale at HEAD (the freeze's
        version commit can change an adapter's files), tools/ops/adapter_forms.sh runs every language at once into
        build/adapter_forms and verdict_table.write_forms writes docs/tests/latest/verdicts-forms.tsv from it (the CPU
        column's write keeps that file; the record step commits it). A red or skipped language FAILS by name. Then THE
        DELIBERATE-MISTAKE CHECK (tools/ops/stand_in_sabotage.py, about 5 minutes on the laptop: every kind of mistake in
        every language's adapter must turn its forms test red; the tree is restored and compared byte for byte), once per
        freeze (release_sabotage): a mistake not caught FAILS the freeze."""
        logs = self.dir / "logs"
        if not VT.forms_gate(ROOT, head):
            self.release_sabotage(head, logs)
            return
        out = ROOT / VT.FORMS_RUN_DIR
        run(["bash", "tools/ops/adapter_forms.sh"], logs / "release-forms.log",
            env=dict(self.orch, ADAPTER_FORMS_DIR=str(out), ADAPTER_FORMS_SABOTAGE="0"), check=False)
        # (the deliberate-mistake check runs once, below, by release_sabotage, not again inside the forms run)
        rc, line = VT.write_forms(ROOT, out)
        if rc != 0:
            raise Failed("the forms tests of %s (%s): %s" % (head[:12], logs / "release-forms.log", line))
        problems = VT.forms_gate(ROOT, head)
        if problems:
            raise Failed("the forms rows of %s after the forms run: %s" % (head[:12], "; ".join(problems)))
        self.release_sabotage(head, logs)

    def release_sabotage(self, head, logs):
        """THE DELIBERATE-MISTAKE CHECK of HEAD beside the forms (release_forms): rc 0 only when every kind of mistake of
        every language applied and turned that language's forms test red. ONCE PER FREEZE: its result is the forms
        table's `sabotage` rows (tools/ops/stand_in_sabotage.py writes them, verdict_table.write_sabotage), and a freeze
        call that finds every language's row passed, executed at HEAD and at its key now (verdict_table.sabotage_gate)
        executes nothing (before 2026-12-15 every call executed it, about 5 minutes, also each poll while the release
        run was pending on the box). A red row is never taken: the check runs again, whole (no --reuse)."""
        if not VT.sabotage_gate(ROOT, head):
            return
        rc = run(["python3", "tools/ops/stand_in_sabotage.py", "--out", str(ROOT / "build" / "stand_in_sabotage")],
                 logs / "release-sabotage.log", env=dict(self.orch), check=False)
        if rc != 0:
            raise Failed("the deliberate-mistake check of %s (%s): rc %s" % (head[:12], logs / "release-sabotage.log",
                                                                             rc))
        problems = VT.sabotage_gate(ROOT, head)
        if problems:
            raise Failed("the deliberate-mistake rows of %s after the check (%s): %s" % (
                head[:12], logs / "release-sabotage.log", "; ".join(problems)))

    # ---- --retool (lane w506, 2026-12-19; Andrew: "freeze the shipped bytes, not a commit"): the checks move, the
    # shipped bytes do not. The 0.9.1 release froze five times in a day, three of them for a check program, a tool or
    # a text; each freeze packed new wheels (their manifests name the build), so every install row, both GPU gates'
    # linked languages, the MATLAB toolbox and the uploads were made again for bytes whose libraries had not changed.
    #: the steps whose answer is read again after a --retool (each part of them carried by its key, or run when a file
    #: it runs with moved); every other step is about the frozen bytes alone and stays as it is
    RETOOL_REASKS = ("gate-nvidia", "gate-amd", "cpu-runners", "smoke-macos", "admit", "publish", "published", "record")

    def retool_refusals(self, source, old, new):
        """Why NEW cannot become THE CHECKS COMMIT (state.checks) of the freeze whose source commit is SOURCE and whose
        checks commit is OLD; [] when it can: NEW descends from OLD, and every path that differs between SOURCE and NEW
        is one no shipped file is built from (RETOOL_MAY_CHANGE; never a file of capi_split.KEY_BUILD). Read from git;
        nothing is built or run."""
        if subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", old, new],
                          capture_output=True).returncode != 0:
            return ["%s does not descend from the checks commit %s" % (new[:12], old[:12])]
        import capi_split   # tools/ops is on sys.path (base)
        keyed = set(capi_split.KEY_BUILD)
        changed = [p for p in git("diff", "--name-only", source, new).splitlines() if p.strip()]
        refused = ["%s is an input of a shipped file" % p for p in changed
                   if p in keyed or not any(p == a or (a.endswith(("/", "_")) and p.startswith(a))
                                            for a in RETOOL_MAY_CHANGE)]
        # the MATLAB toolbox, a shipped file, is built by its workflow as the frozen commit's tag holds it
        refused += ["%s builds the MATLAB toolbox from the frozen commit's tag" % p for p in changed
                    if p in VT.MLTBX_FILES]
        return refused

    def retool(self):
        """`--retool`: THE CHECKS COMMIT moves to the checkout's HEAD and the frozen bytes stay (the same wheels, the
        same candidate tags, the same uploads). Allowed only when retool_refusals is empty. Then the release run of the
        new commit must be green (release_tier: the CPU box carries every row whose key did not move and runs the
        rest; OWED while it runs), and the steps of RETOOL_REASKS are asked again: a GPU gate's columns, smoke, linked
        rows, fast table and device table are carried by their keys unless a file they run with moved (then that part
        runs, on the box); the Apple column and the Mac's rows likewise; the admission is made again from the same
        evidence documents. Nothing is built, staged or uploaded again. Returns the line; FAILS with every refused path
        (the way for those is --refreeze)."""
        if not self.commit:
            raise Failed("--retool: nothing is frozen yet")
        if (self.state["steps"].get("publish") or {}).get("publish") == "pypi" and self.done("publish"):
            raise Failed("--retool: %s is on PyPI: its checks are final" % self.version)
        head = git("rev-parse", "HEAD")
        if head == self.checks:
            return "the checks commit is already %s" % head[:12]
        dirty = [line.split(None, 1)[-1] for line in git("status", "--porcelain", "--untracked-files=no").splitlines()
                 if not line.split(None, 1)[-1].startswith(LATEST_DIR + "/")]
        if dirty:
            raise Failed("--retool: the checkout has changes that are not committed: %s" % ", ".join(dirty[:8]))
        refused = self.retool_refusals(self.commit, self.checks, head)
        if refused:
            raise Failed("--retool refuses %s: %s%s. A change to what ships is a new freeze (--refreeze): its unchanged "
                         "libraries are copied from the store and what ran over them is carried by key" % (
                             head[:12], "; ".join(refused[:8]),
                             "; and %d more" % (len(refused) - 8) if len(refused) > 8 else ""))
        # the boxes fetch the commit: it must be on a pushed branch
        git("push", "-q", "origin", "HEAD")
        if not git("branch", "-r", "--contains", head):
            raise Failed("--retool: HEAD %s is not on any pushed branch" % head[:12])
        # the frozen tree's table of the old checks commit is kept before anything moves (THE KEPT TABLE)
        self.table_keep()
        line = self.release_tier(head, ("cpu",))
        was = self.checks
        self.state.setdefault("retools", []).append(dict(source=self.commit, was=was, to=head, at=now()))
        self.state["checks_commit"] = head
        for s in self.RETOOL_REASKS:
            self.state["steps"].pop(s, None)
        self.save()
        return "the checks commit moved from %s to %s; the frozen bytes are those of %s (manifest %s); %s" % (
            was[:12], head[:12], self.commit[:12],
            str((self.state.get("freeze_manifest") or {}).get("sha256") or "not sealed yet")[:12], line)
