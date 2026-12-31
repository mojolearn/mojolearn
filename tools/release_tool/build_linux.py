# SPDX-License-Identifier: Apache-2.0
"""build-linux: the Linux build on the CPU box, read back (tools/release_tool/; the command is tools/release_capi.py).

  build-linux   tools/cpu_central.sh build <commit> --version <version> [--records-r2 FILE] on the CPU box (the
                orchestrator brings it up). The job (tools/ops/capi_release_build_job.sh) builds every Linux column x
                mode (units and fronts taken from the unit store by key, only the misses compiled), packs, audits and
                smokes the Linux wheels, runs THE CPU COLUMN (tools/ops/core_verify_column.sh over the shipped core
                wheel's libraries, with the records an earlier box of this version put in R2), the install checks of
                every language once, and compiles or takes the fast checks' programs. A rerun reads the job and, green,
                fetches its results: the wheels (each checked against the job's SHA256SUMS), the CPU column's report
                (lanes with no recorded reference yet stop the step until they are recorded and the release is
                re-frozen), the native archives, the fast programs and their keys, the install rows (written at the
                frozen commit). Green, it dispatches verify-smoke.yml once on THE FREEZE BRANCH; the audit step stops
                the release on that run. A measurement build (driver.Candidate) stops after the wheels.
"""

from .base import *  # noqa: F401,F403


class BuildLinux:
    # ---- builds
    def step_build_linux(self):
        st = self.state["steps"].get("build-linux") or {}
        logs = self.rel / "logs"
        dest = self.rel / "linux-build"
        if not st.get("job"):
            cmd = ["bash", "tools/cpu_central.sh", "build", self.commit, "--version", self.version]
            if not self.measurement_build:
                cmd.append("--full-verify")   # the CPU column of the release's one verification
                cmd.append("--strict")        # lane w19-core: strict verify is the release's word only
                if self.record_all:
                    cmd.append("--record-all")   # every unit of the CPU column runs (no prior record taken)
            if self.args.modes:
                cmd += ["--modes", self.args.modes]
            if CW.RS.value() == CW.RS.RELEASE:
                cmd.append("--runtime-as-supplied=release")   # the runtime libraries unchanged (runtime_supplied.py)
            # THE COLUMN RECORDS IN R2 (lane w504, wired by w505): a release's CPU column takes, beside the box's own
            # records, those an earlier box of this version put; the map is a 0600 file staged beside the job (never a
            # URL in the job's environment) and removed here once the submit returned
            with self.records_map(["cpu"]) as recmap:
                if recmap:
                    cmd += ["--records-r2", str(recmap)]
                run(cmd, logs / "build-linux-submit.log", env=self.orch)
            out = (logs / "build-linux-submit.log").read_text(errors="replace")
            job = re.search(r"\b(cpc\d+-\d+)\b", out)
            if not job:
                raise Failed("tools/cpu_central.sh build printed no job id (%s)" % (logs / "build-linux-submit.log"))
            tag = re.search(r"fetch --tag (\S+?)\)?[;\s]", out)
            tag = tag.group(1) if tag else tag_of_job(job.group(1), "cpuchk")
            self.mark("build-linux", "owed", "submitted", job=job.group(1), tag=tag)
            raise Owed("build submitted as %s on the CPU box; rerun the release to read it" % job.group(1))
        rc = run(["bash", "tools/cpu_central.sh", "summary", st["job"]], logs / "build-linux-summary.log",
                 env=self.orch, check=False)
        text = (logs / "build-linux-summary.log").read_text(errors="replace")
        if rc == 2:
            raise Owed("%s still running (%s)" % (st["job"], (text.strip().splitlines() or ["?"])[-1]))
        if rc != 0:
            raise Failed("%s red: %s" % (st["job"], (text.strip().splitlines() or ["?"])[-1]))
        st["tag"] = st.get("tag") or tag_of_job(st["job"], "cpuchk")
        if not st["tag"]:
            raise Failed("%s is green but its R2 tag is unknown (%s)" % (st["job"], logs / "build-linux-submit.log"))
        run([PY, "tools/box_persist.py", "fetch", "--tag", st["tag"], "--dest", dest, "--extract"],
            logs / "build-linux-fetch.log")
        found = sorted(dest.rglob("SHA256SUMS"))
        if not found:
            raise Failed("the fetched results hold no dist/SHA256SUMS (%s)" % dest)
        out = self.dist("linux")
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        for line in found[0].read_text().splitlines():
            if line.strip():
                h, n = line.split(None, 1)
                src = found[0].parent / n.strip()
                if sha256(src) != h:
                    raise Failed("%s does not match the job's SHA256SUMS" % src)
                shutil.copy2(src, out / src.name)
        shutil.copy2(found[0], out / "SHA256SUMS")
        # THE CPU COLUMN (lane changed-only, 2026-12-10): tools/ops/core_verify_column.sh's merged document of the job's
        # core-verify/cpu/ (was the installed smoke's verify-mojolearn_core.json, every lane every time); a measurement
        # build runs no column
        verify = sorted(dest.rglob("core-verify/cpu/core-verify.json"))
        if verify and not self.measurement_build:
            self.keep_report("cpu", verify[0])
            self.keep_record("cpu", verify[0].parent / "column.record.json.gz")
            # THE CPU COLUMN'S OWED LANES (sub-lane R3, 2026-12-08): the job passed its full verify with lanes that
            # have no recorded reference yet (exit 5; a DIFFERS, UNSTABLE, REFUSED or crash made it red above). This
            # run is the one that records them: the package's verify index carries the references (data read at run
            # time since lane w591: no library is rebuilt for them), so the frozen source must carry them before any
            # column is admitted (docs/RELEASE_CHECKLIST.md, the CPU column)
            owed = CC.held_lanes(json.loads(verify[0].read_text()))
            if owed:
                report = self.rel / "reports" / "cpu.json"
                raise Owed("the CPU column verified with %d lane(s) that have no recorded reference (%s): record them "
                           "(python3 tools/ops/gen_verify_table.py --record %s), commit src/core/verify_references/, src/core/verify_references.json "
                           "and python_capi/mojolearn_capi/models/verify_index.rows, then `pixi run release %s --refreeze`" % (
                               len(owed), ", ".join(owed[:5]), report, self.version))
        elif not verify and not self.measurement_build:
            raise Failed("%s left no CPU column evidence (core-verify/cpu/core-verify.json) under %s" % (st["job"], dest))
        line = "%s green; %d Linux wheels in %s" % (st["job"], len(list(out.glob("*.whl"))), out)
        if self.measurement_build:
            return line   # a measurement build dispatches no GitHub workflow (the two below are release-only)
        line += "; " + self.release_native(st["job"], dest)
        line += "; " + self.release_fast(st["job"], dest)
        line += "; " + self.release_installs(st["job"], dest)
        return line + "; " + self.dispatch_release_workflows(st)

    def native(self, platform):
        """THE NATIVE ARCHIVES of PLATFORM (docs/release/HOMEBREW.md): the archives tools/ops/native_archive.py archive
        repackaged from this release's wheels, with their NATIVE-SHA256SUMS."""
        return self.rel / "native" / platform

    def take_native(self, sums, platform):
        """Every archive SUMS (a NATIVE-SHA256SUMS) names, checked against its line, copied with SUMS into
        native(PLATFORM), replacing what was there; FAILS on a mismatch or on no core archive. Returns the count."""
        out = self.native(platform)
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        names = []
        for line in Path(sums).read_text().splitlines():
            if line.strip():
                h, n = line.split(None, 1)
                src = Path(sums).parent / n.strip()
                if not src.is_file() or sha256(src) != h:
                    raise Failed("%s does not match its NATIVE-SHA256SUMS (%s)" % (src, sums))
                shutil.copy2(src, out / src.name)
                names.append(src.name)
        if not any(re.match(r"^mojolearn-\d", n) for n in names):
            raise Failed("%s names no core archive (mojolearn-<version>-<tag>.tar.gz)" % sums)
        shutil.copy2(sums, out / "NATIVE-SHA256SUMS")
        return len(names)

    def release_native(self, job, dest):
        """THE LINUX NATIVE ARCHIVES: the release build job wrote them from its green wheels (tools/ops/
        capi_release_build_job.sh native/, tools/ops/native_archive.py archive); here they are fetched with the results
        (DEST/.../native/) and kept in native("linux") for the candidate. Nothing is built or repackaged here."""
        found = sorted(Path(dest).rglob("native/NATIVE-SHA256SUMS"))
        if not found:
            raise Failed("%s left no native archives (native/NATIVE-SHA256SUMS under %s): the release's Linux build "
                         "writes them after the wheels are packed (CAPI_NATIVE)" % (job, dest))
        n = self.take_native(found[0], "linux")
        return "%d Linux native archives in %s" % (n, self.native("linux"))

    def release_fast(self, job, dest):
        """THE FAST CHECKS' PROGRAMS: the release build job compiled them for each GPU gate (tools/ops/
        capi_release_build_job.sh CAPI_FAST_CHECKS, results fast-checks/); here each archive is checked against
        FAST-SHA256SUMS and kept in the release's directory for the candidate, which the gates fetch them from."""
        found = sorted(Path(dest).rglob(FAST_DIR + "/" + FAST_SUMS))
        if not found:
            raise Failed("%s left no fast check programs (%s/%s under %s): the release's Linux build compiles them "
                         "(CAPI_FAST_CHECKS)" % (job, FAST_DIR, FAST_SUMS, dest))
        out = self.rel / FAST_DIR
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        shutil.copy2(found[0], out / FAST_SUMS)
        for line in found[0].read_text().splitlines():
            if line.strip():
                shutil.copy2(found[0].parent / line.split(None, 1)[1].strip(), out)
        # (lane w505) WHAT THE PROGRAMS ARE, per fast target: the programs' key fields (<target>/logs/set-key.json:
        # tools/ops/fast_check_sets.py key_fields, THE PROGRAM KEYS of verdict_table.py carry_fast_table). Kept in the
        # freeze's state; a missing file only turns the whole-table carry it serves off (the fast checks then run, each
        # row carried or not at its own key: tools/release_tool/fast_rows.py)
        programs = {}
        for vendor in GATE_COLUMNS:
            t = self.fast_target(vendor)
            try:
                programs[t] = json.loads((found[0].parent / t / "logs" / "set-key.json").read_text())
            except (OSError, ValueError):
                pass
        self.state["fast_programs"] = programs        # (saved with the step's record: go() marks it)
        return "%d archives of fast check programs in %s (program keys of %s)" % (
            len(self.fast_assets()) - 1, out, ",".join(sorted(programs)) or "none")

    def fast_assets(self):
        """The candidate's archives of THE FAST CHECKS' PROGRAMS, one per target of check_tiers.FAST_TARGETS, each of the
        bytes its FAST-SHA256SUMS line names, and that file. They ship nothing to PyPI."""
        sums = self.rel / FAST_DIR / FAST_SUMS
        if not sums.is_file():
            raise Owed("the fast checks' programs are not made yet (build-linux)")
        listed = {n.strip(): h for h, n in (ln.split(None, 1) for ln in sums.read_text().splitlines() if ln.strip())}
        want = ["fast-checks-%s.tar.gz" % t for t in VT.CT.FAST_TARGETS]
        if sorted(listed) != sorted(want):
            raise Failed("%s names %s, not %s" % (sums, sorted(listed) or "nothing", want))
        for name in want:
            path = sums.parent / name
            if not path.is_file() or sha256(path) != listed[name]:
                raise Failed("%s does not match its %s" % (path, FAST_SUMS))
        return [sums.parent / name for name in want] + [sums]

    def linux_artifacts(self):
        """The sha256 of the release's dist/linux/SHA256SUMS (the Linux wheels build-linux fetched and checked), "" before
        they exist: the artifacts every install row must be of (verdict_table.install_gate)."""
        sums = self.dist("linux") / "SHA256SUMS"
        return sha256(sums) if sums.is_file() else ""

    def native_artifacts(self):
        """The sha256 of the candidate's NATIVE-SHA256SUMS (native_assets wrote it), "" before it exists: the native
        archives the toolbox's install row must be made of (verdict_table.install_gate, THE MLTBX ROW;
        .github/workflows/matlab-toolbox.yml downloads them from the candidate, docs/release/MATLAB.md)."""
        sums = self.rel / "NATIVE-SHA256SUMS"
        return sha256(sums) if sums.is_file() else ""

    def release_installs(self, job, dest):
        """THE INSTALL ROWS of the release (tools/ops/verdict_table.py install_gate; AGENTS.md part 2 "One install check
        per language at the release"). The release's Linux build job ran tools/ops/install_checks.sh ONCE over the wheels
        it packed (tools/ops/capi_release_build_job.sh: every language installed from them into a fresh directory, its
        program run over the real library); its results came back with the fetch (DEST/.../install-checks/). Here they
        become the rows (verdict_table.write_install, at the frozen commit, of these wheels; refused for checks the box
        ran at another commit): a red or missing language FAILS the step by name, with what the job's summary says of
        it. Nothing is executed again here."""
        found = sorted(Path(dest).rglob("install-checks/artifacts.sha256"))
        if not found:
            raise Failed("%s left no install checks (install-checks/ under %s): the release's Linux build runs "
                         "tools/ops/install_checks.sh after the wheels are packed" % (job, dest))
        run_dir = found[0].parent
        want = self.linux_artifacts()
        if VT.install_artifacts(run_dir) != want:
            raise Failed("the install checks of %s installed other wheels (%s) than the release's dist/linux/SHA256SUMS "
                         "(%s)" % (job, VT.install_artifacts(run_dir)[:12] or "none", want[:12]))
        # (lane w501) in THE FROZEN TREE: a commit on the release checkout's branch while the box job ran changes nothing
        if self.repo_git("rev-parse", "HEAD") != self.commit:
            raise Failed("the checkout %s is at %s, not the frozen %s: the install rows are written at the frozen "
                         "commit" % (self.repo, self.repo_git("rev-parse", "HEAD")[:12], self.commit[:12]))
        rc, written = VT.write_install(self.repo, run_dir, job=job)
        if rc != 0:
            summary = run_dir / "SUMMARY.md"
            red = [ln for ln in summary.read_text(errors="replace").splitlines() if ln.startswith("- ") and ": red:" in ln] \
                if summary.is_file() else []
            raise Failed("the install checks of %s (%s): %s%s" % (job, run_dir, written,
                                                                  (" | " + " | ".join(red[:9])) if red else ""))
        problems = VT.install_gate(self.repo, self.commit, want)
        if problems:
            raise Failed("the install rows of %s after the write: %s" % (self.commit[:12], "; ".join(problems)))
        return "every language's install check green (%s/%s)" % (LATEST_DIR, VT.INSTALL_TABLE)

    def dispatch_release_workflows(self, st):
        """THE RELEASE-ONLY GITHUB WORKFLOWS (lane w13-ci, 2026-12-12; before, every measurement build dispatched
        them): .github/workflows/verify-smoke.yml on the frozen commit's built core wheel, given the release sha and
        version (tools/ops/verify_smoke_dispatch.py dispatch(); adapter-tests.yml went 2026-12-14: each language
        adapter's test is its forms test, tools/ops/adapter_forms.sh). Once per green build-linux of the release: the token is kept
        in the step's record (KEPT); a failed dispatch fails the step by name. The audit step stops the release on that
        run (verify_smoke_gate, lane w483; before, it only reported)."""
        if st.get("verify_smoke"):
            return "release workflows dispatched (run-name token %s)" % st["verify_smoke"]
        import verify_smoke_dispatch as VS   # tools/ops is on sys.path (module top)
        # on THE FREEZE BRANCH (lane w501: a detached release checkout has no HEAD ref, "No ref found for: HEAD"),
        # named explicitly; (lane w505, w502's NEED 3) never a detached HEAD: with no frozen commit there is no freeze
        # branch, and a ref that is not the freeze branch (HEAD, empty) is refused before anything is uploaded
        ref = self.freeze_branch if self.commit else ""
        if not self.commit or ref in ("", "HEAD") or not ref.endswith(self.commit[:10]):
            raise Failed("the release workflows are dispatched on the freeze branch release/%s-frozen-<sha10>, never a "
                         "detached HEAD: no frozen commit names one (%r)" % (self.version, ref))
        try:
            token = VS.dispatch(self.dist("linux"), ref=ref, commit=self.commit, release=self.version)
        except SystemExit as e:
            raise Failed("the release workflows of %s %s were not dispatched: %s" % (self.version, self.commit[:12], e))
        st["verify_smoke"] = token
        self.state["steps"]["build-linux"] = st
        self.save()
        return "release workflows dispatched (verify-smoke.yml; run-name token %s)" % token
