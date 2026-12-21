# SPDX-License-Identifier: Apache-2.0
"""cpu-runners: THE CPU COLUMNS ON GITHUB'S FREE RUNNERS (lane w525, 2026-12-21; Andrew: "adding an Apple Arm CPU
verification run alongside the existing x86 CPU run at release time. Both should compare against the same references
... we can run both in parallel right? in github for free?"; AGENTS.md part 2 "Two CPU architectures at the release").
tools/release_tool/; the command is tools/release_capi.py.

For every CPU column of tools/ops/release_targets.py CPU_COLUMNS whose `runs` is github (today one: cpu-arm64-macos, the
macOS package's CPU library on GitHub's free standard Apple silicon runner), the same column tool as every other column
(tools/ops/core_verify_column.sh --target host) over the SEALED package of the column's platform, against the
references compiled into it (recorded from the x86-64 Linux column `cpu` only). One step for all of them, one workflow
(.github/workflows/cpu-column.yml) with the column named: no second mechanism.

  1. THE CARRY: the column's content key (carry.column_key: the platform's library set by content, its manifests' rows,
     the verify harness, COLUMN_RUNNER and the workflow, the version, the column word). A green run of an earlier
     freeze of this version under the same key is taken with its evidence (evidence.take_carried): an unchanged macOS
     CPU library is not run again and nothing is dispatched.
  2. Otherwise the workflow is dispatched ONCE per freeze on the freeze branch (after a --retool, a branch at the
     checks commit: runner_ref), with the checks commit (`ref`), the
     gate-inputs tag the candidate step sealed, the package's file name and the sha256 the candidate step sealed it
     with, the runner label of the package's platform tag floor (tools/ops/release_channels.py macos_runners: macos-15
     for macosx_15_0, macos-26 for macosx_26_0; only GitHub's free standard labels, CPU_COLUMN_RUNNERS), and a
     run-name token of 16 hex digits kept in the step's record (KEPT `tokens`); OWED: the rest of the run goes on (the toolbox, this Mac's Apple
     column, the gates on their boxes) and a rerun reads it.
  3. Read on a rerun, found by its WHOLE run-name (runner_title: column, version, checks commit, token; audit w525a):
     owed while it runs; a run that ended cancelled, timed out or anything but success or failure FAILS (never read as
     green; --retry runs it again); completed, its artifact cpu-column-<column>-<token> is downloaded and judged:
     machine.json must say this dispatch (token, version, gate-inputs tag), the column's machine (system and
     architecture of CPU_COLUMNS), the dispatched package (name, sealed sha256) and checks commit, and an installed CPU
     library whose sha256 is the sealed package's own file (carry.library_files); the evidence document must be of the
     host library in `identical`, of this version, and say the column's machine (core_verify_admit.machine_problem). A
     red column FAILS naming every test that did not match the recorded references (DIFFERS, REFUSED, UNSTABLE, OWED, a
     WRONG answer) with both digests: a bug to fix in code, never a reference.
     A green one is kept as reports/<column>.json and records/<column>.record.json.gz (evidence.keep_report,
     keep_record), which admit admits beside every other column (one digest per lane across all of them) and the
     record step writes into docs/tests/latest/release/core-verify/ like every column's; and put in THE CARRY.

Tests of GPU-only names are NOT_ON_COLUMN there exactly as on the x86 column (core/verify_run.mojo
`_is_gpu_only_here`: the rule is the CPU column's, not the architecture's), and the column records no references:
`--allow-owed` is never passed. `--retry cpu-runners` (a runner GitHub did not give, a download that failed) drops the
record and dispatches again with the same inputs; `--redo cpu-runners` also takes nothing from THE CARRY.

PARALLEL PLAN: on the runner, the workflow's (one process per verify unit, as many as its memory holds, each unit's
lanes over every core; the plan and the busy cores of total in its log and machine.json). Here: one column after
another (a few small calls to gh; serial by nature).
"""

from .base import *  # noqa: F401,F403

STEP = "cpu-runners"
#: the outcomes of a column's cell that are a pass there (a GPU-only test is NOT_ON_COLUMN on a CPU column)
PASSING = ("MATCHED", "NOT_ON_COLUMN")


class CpuRunners:
    def step_cpu_runners(self):
        columns = CW.RT.runner_columns()
        if not columns:
            return "no CPU column runs on a GitHub runner (tools/ops/release_targets.py CPU_COLUMNS)"
        if not self.done("candidate"):
            raise Owed("the candidate's gate-inputs tag is not sealed yet (candidate): the CPU columns run its sealed "
                       "packages")
        done, owed, failed = [], [], []
        for column in columns:   # the CPU columns of the one list run on GitHub (one today)
            try:
                done.append(self.runner_column(column))
            except Owed as e:
                owed.append("%s: %s" % (column, e))
            except Failed as e:
                failed.append((column, e))
        if failed:
            raise Failed("; ".join("%s: %s" % (c, e) for c, e in failed) + (
                "; and %s" % "; ".join(owed + done) if owed or done else ""), kind=failed[0][1].kind or "product")
        if owed:
            raise Owed("; ".join(owed + done))
        return "; ".join(done)

    def runner_package(self, platform):
        """(wheel, sealed sha256) of the PLATFORM's package that holds the CPU library (macOS: the one mojolearn wheel;
        Linux: mojolearn_core), checked to be the bytes the candidate step sealed on the gate-inputs tag
        (state gate_assets). FAILS otherwise."""
        pattern = "mojolearn-*.whl" if platform == "macos" else "mojolearn_core-*.whl"
        wheels = sorted(self.dist(platform).glob(pattern))
        if len(wheels) != 1:
            raise Failed("the %s package holding the CPU library: %d files %s in %s" % (
                platform, len(wheels), pattern, self.dist(platform)))
        wheel = wheels[0]
        sealed = (self.state.get("gate_assets") or {}).get(str(wheel.relative_to(self.rel)), "")
        if not sealed:
            raise Failed("%s is not among the files the candidate step sealed on %s" % (wheel.name, self.gate_tag))
        if sha256(wheel) != sealed:
            raise Failed("%s is not the bytes sealed on %s (%s): --refreeze" % (wheel.name, self.gate_tag, sealed[:12]))
        return wheel, sealed

    @staticmethod
    def runner_label(platform, wheel):
        """The free GitHub runner a CPU column of PLATFORM runs WHEEL on: for macOS the label of the wheel's platform
        tag floor (tools/ops/release_channels.py macos_runners: macosx_15_0 -> macos-15, Apple silicon). FAILS when
        no hosted runner can install it, and for a platform with no runner rule (no Linux arm64 CPU library ships)."""
        if platform != "macos":
            raise Failed("no runner rule for a %s CPU column (tools/release_tool/cpu_runners.py runner_label)"
                         % platform)
        import release_channels as CH   # tools/ops is on sys.path (base)
        labels, problems = CH.macos_runners([wheel.name])
        if problems or not labels:
            raise Failed("no free GitHub runner installs %s: %s" % (wheel.name, "; ".join(problems) or "no label"))
        # (audit w525a) ONLY GitHub's free STANDARD macOS labels (Andrew, 2026-11-27; the workflow's guard job refuses
        # any other too): the wheel's floor label, which must be one of them
        if labels[0] not in CPU_COLUMN_RUNNERS:
            raise Failed("%s installs first on %s, which is not one of GitHub's free standard macOS labels (%s): no "
                         "other Apple machine is used" % (wheel.name, labels[0], ", ".join(CPU_COLUMN_RUNNERS)))
        return labels[0]

    def runner_title(self, column, token):
        """The whole run-name of COLUMN's dispatch with TOKEN (.github/workflows/cpu-column.yml `run-name`: "cpu-column
        <column> <release> <ref> <token>", ref the checks commit): the one run the step reads."""
        return "cpu-column %s %s %s %s" % (column, self.version, self.checks, token)

    def runner_branch(self):
        """The name of the branch runner_ref dispatches on (and the run list is read from); pushes nothing."""
        return self.freeze_branch if self.checks == self.commit else "release/%s-checks-%s" % (
            self.version, self.checks[:10])

    def runner_ref(self):
        """The branch the CPU columns' workflow is dispatched on: THE FREEZE BRANCH (at the frozen commit) while the
        checks commit is the frozen one; after a --retool, release/<version>-checks-<sha10> pushed at the checks commit
        (a branch of that name at another commit cannot exist: the name holds the sha). FAILS naming git's words when
        the push is refused."""
        branch = self.runner_branch()
        if branch == self.freeze_branch:
            return branch
        try:
            git("push", "-q", "origin", "%s:refs/heads/%s" % (self.checks, branch))
        except subprocess.CalledProcessError as e:
            raise Failed("the checks branch %s was not pushed: %s" % (branch, (e.stderr or "").strip()[-300:]),
                         kind="infrastructure")
        return branch

    def runner_column(self, column):
        """One CPU column on its GitHub runner (the module note): carried, dispatched (OWED), running (OWED), or read.
        Returns the step's words for it."""
        platform = CW.RT.column_platform(column)
        key = self.column_key(column)
        entry, why = self.carried("column:" + column, key, STEP)
        if entry:
            self.take_carried(column, entry, key)
            return "%s column %s" % (column, why)
        wheel, sealed = self.runner_package(platform)
        st = self.state["steps"].get(STEP) or {}
        tokens = dict(st.get("tokens") or {})
        token = tokens.get(column)
        logs = self.rel / "logs"
        if not token:
            import secrets
            # (audit w525a) 16 hex digits (the workflow's guard refuses any other), and the run is found below by its
            # WHOLE run-name (column, version, checks commit and this token), so no other run can be taken for it
            token = secrets.token_hex(8)
            runner = self.runner_label(platform, wheel)
            # on THE FREEZE BRANCH (never a detached HEAD), with the checks commit whose column tool, verify tables and
            # adapter run (state.checks); after a --retool, on a branch at the checks commit, so the workflow that runs
            # is the one column_key hashed (it reads the checks tree's copy)
            ref = self.runner_ref()
            inputs = dict(column=column, runner=runner, ref=self.checks, release=self.version, tag=self.gate_tag,
                          wheel_name=wheel.name, wheel_sha256=sealed, token=token)
            cmd = ["gh", "workflow", "run", CPU_COLUMN_WORKFLOW, "--repo", REPO, "--ref", ref]
            for k in CPU_COLUMN_INPUTS:
                cmd += ["-f", "%s=%s" % (k, inputs[k])]
            run(cmd, logs / ("cpu-column-%s-dispatch.log" % column))
            tokens[column] = token
            self.state["steps"][STEP] = dict(st, tokens=tokens)
            self.save()
            raise Owed("%s dispatched on %s (%s on %s, the sealed %s; run-name token %s): rerun the release to read "
                       "it" % (CPU_COLUMN_WORKFLOW, ref, column, runner, wheel.name, token))
        run(["gh", "run", "list", "--repo", REPO, "--workflow", CPU_COLUMN_WORKFLOW, "--branch", self.runner_branch(),
             "--event", "workflow_dispatch", "--limit", "100", "--json", "databaseId,displayTitle,status,conclusion"],
            logs / ("cpu-column-%s-list.log" % column))
        try:
            runs = json.loads((logs / ("cpu-column-%s-list.log" % column)).read_text() or "[]")
        except ValueError:
            raise Owed("the run list of %s could not be read (%s)" % (CPU_COLUMN_WORKFLOW, logs))
        # (audit w525a) THE RUN IS THE ONE WHOSE WHOLE RUN-NAME IS THIS DISPATCH'S (cpu-column.yml run-name: the column,
        # the version, the checks commit and the token), never a run that only shares a word with it
        title = self.runner_title(column, token)
        mine = [r for r in runs if (r.get("displayTitle") or "").strip() == title]
        if len(mine) > 1:
            raise Failed("%d %s runs are named %r: --retry %s" % (len(mine), CPU_COLUMN_WORKFLOW, title, STEP),
                         kind="infrastructure")
        if not mine:
            raise Owed("the %s run %r is not listed yet" % (CPU_COLUMN_WORKFLOW, title))
        run_id = str(mine[0]["databaseId"])
        status, conclusion = mine[0].get("status"), mine[0].get("conclusion")
        if status != "completed":
            raise Owed("%s run %s is %s" % (CPU_COLUMN_WORKFLOW, run_id, status))
        if conclusion not in ("success", "failure"):
            # (audit w525a) A CANCELLED, TIMED-OUT OR OTHERWISE UNFINISHED RUN IS A FAILURE, never read as green (and
            # nothing of its artifact is taken): the same inputs run again with --retry
            raise Failed("%s run %s ended %s, not success: the %s column did not run to its end (gh run view %s --repo "
                         "%s): --retry %s" % (CPU_COLUMN_WORKFLOW, run_id, conclusion, column, run_id, REPO, STEP),
                         kind="infrastructure")
        dest = self.rel / ("cpu-column-%s-%s" % (column, run_id))
        if not dest.is_dir():
            with tempfile.TemporaryDirectory(dir=str(self.rel)) as folder:
                rc = run(["gh", "run", "download", run_id, "--repo", REPO, "-n", "cpu-column-%s-%s" % (column, token),
                          "-D", folder], logs / ("cpu-column-%s-download.log" % column), check=False)
                if rc != 0:
                    raise Failed("%s run %s ended %s and its artifact could not be downloaded (%s; gh run view %s "
                                 "--repo %s): --retry %s" % (CPU_COLUMN_WORKFLOW, run_id, mine[0].get("conclusion"),
                                                             logs / ("cpu-column-%s-download.log" % column), run_id,
                                                             REPO, STEP), kind="infrastructure")
                Path(folder).rename(dest)
        return self.read_runner_column(column, dest, wheel, sealed, run_id, conclusion, key, token)

    def read_runner_column(self, column, dest, wheel, sealed, run_id, conclusion, key, token):
        """Judge the downloaded artifact DEST of COLUMN's run RUN_ID (the module note, 3); keep and carry a green one.
        Returns the step's words; FAILS naming what is wrong (every test that did not match, by name)."""
        platform = CW.RT.column_platform(column)
        row = CW.RT.CPU_COLUMNS[column]
        try:
            machine = json.loads((dest / "machine.json").read_text())
        except (OSError, ValueError) as e:
            raise Failed("%s run %s (%s) left no machine.json in its artifact (%s): --retry %s" % (
                CPU_COLUMN_WORKFLOW, run_id, conclusion, e, STEP), kind="infrastructure")
        # (audit w525a) THE REPORT IS TAKEN ONLY WHEN IT IS THIS DISPATCH'S, ON THE COLUMN'S MACHINE, OF THE SEALED
        # PACKAGE AND THE CHECKS COMMIT, WITH THE SEALED CPU LIBRARY INSTALLED: machine (system, architecture), package
        # (name, digest), commit, version, tag and token all as dispatched, and the installed library's sha256 the
        # sealed package's own
        system = "Darwin" if platform == "macos" else "Linux"
        want = {"column": column, "system": system, "arch": row["arch"], "wheel_name": wheel.name,
                "wheel_sha256": sealed, "ref": self.checks, "release": self.version, "tag": self.gate_tag,
                "token": token, "lib_file": "libmojolearn_core.%s" % ("dylib" if platform == "macos" else "so")}
        wrong = ["%s %r, not %r" % (k, machine.get(k), v) for k, v in want.items() if machine.get(k) != v]
        # the installed CPU library is the sealed package's own file (the shipped bytes, carry.library_files)
        lib_want = self.library_files(platform).get(machine.get("lib_file") or "")
        if not lib_want or machine.get("lib_sha") != lib_want:
            wrong.append("the installed %s is %s, the sealed package's %s" % (
                machine.get("lib_file") or "CPU library", str(machine.get("lib_sha") or "unknown")[:12],
                str(lib_want or "none")[:12]))
        if wrong:
            self.carry_drop("column:" + column, key)
            raise Failed("%s run %s is not the %s column of this freeze's sealed package: %s" % (
                CPU_COLUMN_WORKFLOW, run_id, column, "; ".join(wrong)))
        where = "%s %s (%s, %s cores, %s GiB, %s %s; the runner %s)" % (
            machine.get("system"), machine.get("arch"), machine.get("cpu_name") or "?", machine.get("cores") or "?",
            int(machine.get("mem_kb") or 0) // 1048576, machine.get("imageos") or "", machine.get("imageversion") or "",
            machine.get("runner_label") or "?")
        plan = "%s verify unit(s) at once, busy cores %s of %s" % (machine.get("workers") or "?", machine.get(
            "busy") or "not sampled", machine.get("cores") or "?")
        doc_path = dest / "column" / "core-verify.json"
        try:
            doc = json.loads(doc_path.read_text())
        except (OSError, ValueError) as e:
            self.carry_drop("column:" + column, key)
            raise Failed("%s run %s (%s) on %s wrote no evidence document (%s; column rc %s): gh run view %s --repo %s"
                         % (CPU_COLUMN_WORKFLOW, run_id, conclusion, where, e, machine.get("rc") or "?", run_id, REPO),
                         kind="product" if machine.get("rc") else "infrastructure")
        # (audit w525a) the document is of the host library in `identical`, of this version, and ran on the column's
        # machine (tools/ops/core_verify_merge.py "machine"; tools/ops/core_verify_admit.py machine_problem, the rule
        # admit applies)
        import core_verify_admit as ADM   # tools/ops is on sys.path (base)
        prov = doc.get("provenance") or {}
        bad_doc = []
        if prov.get("device_code") != 1:
            bad_doc.append("device_code %r, not the host library's 1" % prov.get("device_code"))
        if prov.get("numeric_mode") != "identical":
            bad_doc.append("a %r library, not identical" % prov.get("numeric_mode"))
        if str(prov.get("version")) != str(self.version):
            bad_doc.append("version %s, not %s" % (prov.get("version"), self.version))
        elsewhere = ADM.machine_problem(column, doc, required=True)
        if elsewhere:
            bad_doc.append(elsewhere)
        if bad_doc:
            self.carry_drop("column:" + column, key)
            raise Failed("%s run %s wrote an evidence document that is not the %s column's: %s" % (
                CPU_COLUMN_WORKFLOW, run_id, column, "; ".join(bad_doc)))
        cells = doc.get("cells") or []
        # every test that did not match, by name, with both digests (the first 16 hex; failed.txt in the artifact holds
        # them whole)
        failed = sorted("%s (%s, digest %s, reference %s%s)" % (
            c.get("lane"), c.get("outcome"), str(c.get("digest") or "-")[:16], str(c.get("expected") or "-")[:16],
            ", answer WRONG" if str(c.get("answer", "")).upper() == "WRONG" else "")
            for c in cells if str(c.get("outcome", "")).upper() not in PASSING
            or str(c.get("answer", "")).upper() == "WRONG")
        if conclusion != "success" or doc.get("exit") != 0 or failed or not cells:
            self.carry_drop("column:" + column, key)
            # A TEST THAT DIFFERS ON ARM FROM THE REFERENCE IS A FAILURE NAMING THE TEST (AGENTS.md "Two CPU
            # architectures at the release"), never a new reference: nothing here records one
            named = (": " + ", ".join(failed[:30]) + (", and %d more" % (len(failed) - 30) if len(failed) > 30
                                                      else "")) if failed else ""
            raise Failed("the %s column (run %s, %s) on %s: verdict %s, exit %s; %d of %d verify tests did not match "
                         "the recorded references%s (%s; gh run view %s --repo %s)" % (
                             column, run_id, conclusion, where, doc.get("verdict"), doc.get("exit"), len(failed),
                             len(cells), named, dest / "column" / "SUMMARY.txt", run_id, REPO), kind="product")
        self.keep_report(column, doc_path)
        self.keep_record(column, dest / "column" / "column.record.json.gz")
        self.state.setdefault("carried", {}).pop(column, None)   # run now: no carried evidence stands for it
        self.carry_put("column:" + column, key, report=doc_path, record=dest / "column" / "column.record.json.gz",
                       tag="gh-%s" % run_id, machine=where)
        self.save()
        counts = doc.get("counts") or {}
        return "%s column verified on %s, run %s: %d verify tests, %d matched the recorded references, %d not on " \
               "this column (GPU-only); %s" % (column, where, run_id, len(cells), int(counts.get("matched") or 0),
                                               int(counts.get("not_on_column") or 0), plan)
