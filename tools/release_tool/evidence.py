# SPDX-License-Identifier: Apache-2.0
"""The evidence a gate leaves and what a freeze may take of it (tools/release_tool/; the command is
tools/release_capi.py): the columns' reports and records kept in the release's directory, the linked rows and the fast
table written into the evidence table (docs/tests/latest/ of the frozen tree, tools/ops/verdict_table.py), THE CARRY's
plan of one gate (what runs and why), the column records in R2 handed to a box (tools/column_records.py), and the two
re-checks admit and publish make: the gated bytes are the candidate's (gated_problems), and a carried part's kept
files still hash to what was kept (gates.carried_problems).
"""

from .base import *  # noqa: F401,F403


class Evidence:
    def gated_problems(self):
        """THE GATED BYTES (admit, lane w501): what makes the gates' evidence not the candidate's. Every Linux wheel
        stage-linux staged must be in the candidate (gate_assets) with the same sha256 and still on disk with it, the
        candidate may hold no Linux wheel the gates did not run, and each gate step's record must name the staged
        inputs (the sha256 of the staged dist/linux/SHA256SUMS). [] when the gates ran exactly the candidate's
        Linux wheels."""
        staged = self.state.get("linux_assets") or {}
        sealed = self.state.get("gate_assets") or {}
        problems = []
        wheels = {n: h for n, h in staged.items() if n.endswith(".whl")}
        if not wheels:
            problems.append("no gated Linux wheel is recorded (stage-linux)")
        for n, h in sorted(wheels.items()):
            if sealed.get(n) != h:
                problems.append("the gated wheel %s is %s, the candidate's is %s" % (
                    Path(n).name, h[:12], (sealed.get(n) or "missing")[:12]))
            elif not (self.rel / n).is_file() or sha256(self.rel / n) != h:
                problems.append("the gated wheel %s is no longer those bytes on disk (%s)" % (Path(n).name,
                                                                                              self.rel / n))
        linux = str(self.dist("linux").relative_to(self.rel)) + "/"
        problems += ["the candidate's wheel %s was not gated" % Path(n).name for n in sorted(sealed)
                     if n.startswith(linux) and n.endswith(".whl") and n not in wheels]
        want = self.state.get("linux_sums_sha256")
        for vendor in GATE_COLUMNS:
            got = (self.state["steps"].get("gate-" + vendor) or {}).get("inputs")
            if not want or got != want:
                problems.append("gate-%s ran the Linux inputs %s, not the staged %s" % (
                    vendor, (got or "none")[:12], (want or "none")[:12]))
        return problems

    @contextlib.contextmanager
    def records_map(self, columns, library_sha=None):
        """THE COLUMN RECORDS IN R2 (tools/column_records.py, lane w504; wired by lane w505): yields the path of a new
        0600 map file (presigned GETs of the newest records of this version per column, the exact library bytes first,
        and one PUT per column for this job's green record) in a 0700 directory under the release's, removed when the
        block ends; or None (said) when no map can be made (no R2 credentials, a listing that fails), and for a
        measurement build (no release version's records). The map is handed to the submit tools as --records-r2 FILE,
        never in an environment value or an argument holding a URL. LIBRARY_SHA: {column: the sha256 of its front
        library as columns.json lists it} (the gates; the CPU build has none before it is built)."""
        if self.measurement_build:
            yield None
            return
        import column_records as RECORDS   # tools/ is on sys.path (module top)
        self.dir.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="records-map-", dir=str(self.dir)))
        try:
            try:
                path = RECORDS.write_map(folder / RECORDS.MAP_NAME,
                                         RECORDS.map_text(self.version, list(columns), library_sha or {}))
            except (OSError, ValueError, SystemExit, KeyError) as e:
                print("no R2 record map (%s): the %s column(s) use the box's own priors only" % (
                    str(e)[:200], ",".join(columns)))
                path = None
            yield path
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def library_sha(self, library):
        for wheel in self.wheels():
            with zipfile.ZipFile(wheel) as z:
                for n in z.namelist():
                    if n == "mojolearn/lib/columns.json":
                        for c in json.loads(z.read(n)).get("columns", []):
                            if c["library"] == library:
                                return c["sha256"]
        return None

    # (advance and taken_by_content, the "advance records" under release/advance-records/ keyed by the front library's
    # sha256 alone, went with lane w501: that key named neither the units nor the shared libraries a column runs, nor the
    # harness, nor the version (a record of another version was taken). THE CARRY replaces them: column_key, carried)

    def keep_report(self, column, report):
        """A column's core verify report in this release's directory (reports/<column>.json): what admit admits."""
        report = Path(report)
        if not report.is_file():
            raise Failed("no core verify report %s" % report)
        dst = self.rel / "reports" / ("%s.json" % column)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(report, dst)

    def keep_record(self, column, record):
        """A column's record file (tools/release_changed.py pack: its passed units, its keys when bound) in this
        release's directory: the record step commits it, and the next release's columns reuse from it (lane
        changed-only). A column without one (taken whole by content, or run by an older tool) is only not reusable."""
        record = Path(record)
        dst = self.rel / "records" / ("%s.record.json.gz" % column)
        if record.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(record, dst)
        elif dst.is_file():
            dst.unlink()   # never a record of other bytes beside this release's report

    @staticmethod
    def linked_installs(dest):
        """What is wrong with the linked languages' install checks of a fetched gate job (DEST/.../install-linked/,
        tools/ops/capi_gpu_gate_job.sh CAPI_INSTALL_LINKED), "" when they ran and every row is green: the checks did
        not run, their result line is not green (with the red rows' lines: on AMD the row bound-hip is the
        measurement that decides the linked default, adapters/select/mojolearn_select.c SEL_LINKED_AMD), or a row
        of go, rust, cpp or mojo has no exit word 0. Nothing is executed here."""
        found = sorted(Path(dest).rglob(LINKED_DIR + "/SUMMARY.md"))
        if not found:
            return "no %s/SUMMARY.md in the job's results (the box job did not run tools/ops/install_checks.sh)" % LINKED_DIR
        text = found[-1].read_text(errors="replace")
        result = re.search(r"^result: (.*)$", text, re.M)
        if not result or result.group(1) != "green":
            red = [ln for ln in text.splitlines() if ln.startswith("- ") and ": red:" in ln]
            return "%s%s" % (result.group(1) if result else "no result line", (" | " + " | ".join(red[:5])[:900]) if red else "")
        rows = {p.name: p.read_text().strip() for p in (found[-1].parent / "rc").glob("*")}
        missing = [lang for lang in LINKED_LANGUAGES
                   if not any(name.startswith(lang + "-") and word == "0" for name, word in rows.items())]
        return ("no green row of %s (rc/: %s)" % (", ".join(missing), ", ".join(sorted(rows)) or "empty")) if missing else ""

    def linked_owed(self, vendor):
        """What is missing among this release's linked rows of VENDOR's GPU gate (verdict_table.install_gate, THE LINKED
        ROWS: executed at the frozen commit, of the release's Linux wheels); [] when every one is there."""
        return VT.install_gate(self.repo, self.checks, self.linux_artifacts(), linked=(LINKED_WORD[vendor],),
                               languages=False)

    def write_linked(self, vendor, job, dest):
        """THE LINKED ROWS from a green gate job's install-linked/ (verdict_table.write_install): written at the frozen
        commit beside the other install rows, then read back as the publish gate reads them. Checks of other wheels than
        the release's, or of another commit, fail the step. Nothing is executed here."""
        run_dir = sorted(Path(dest).rglob(LINKED_DIR + "/SUMMARY.md"))[-1].parent
        want = self.linux_artifacts()
        if VT.install_artifacts(run_dir) != want:
            raise Failed("the linked install checks of %s installed other wheels (%s) than the release's "
                         "dist/linux/SHA256SUMS (%s)" % (job, VT.install_artifacts(run_dir)[:12] or "none named", want[:12]))
        if self.repo_git("rev-parse", "HEAD") != self.checks:
            raise Failed("the checkout %s is at %s, not the frozen %s: the linked rows are written at the frozen "
                         "commit" % (self.repo, self.repo_git("rev-parse", "HEAD")[:12], self.checks[:12]))
        rc, written = VT.write_install(self.repo, run_dir, job=job, unit=LINKED_WORD[vendor])
        if rc != 0:
            raise Failed("the linked install checks of %s (%s): %s" % (job, run_dir, written))
        problems = self.linked_owed(vendor)
        if problems:
            raise Failed("the linked rows of %s after the write: %s" % (self.checks[:12], "; ".join(problems)))

    def fast_owed(self, vendor):
        """What is missing of THE FAST CHECKS of VENDOR's GPU gate (verdict_table.release_fast_gate: the table of its
        fast column written for the frozen commit, every check that runs there passed); [] when it is all there. The
        selection is read from this checkout once per release run."""
        if self._fast_checks is None:
            self._fast_checks = VT.CT.fast_checks(self.repo)
        problems = VT.release_fast_gate(self.repo, self.checks, (LINKED_WORD[vendor],), self._fast_checks)
        if problems or not getattr(self._fast_checks, "covered", None) \
                or self.fast_target(vendor) not in VT.CT.FAST_TARGETS:
            return problems   # (no fast table is asked of this gate: nothing of its own to check)
        return self.fast_table_problems(vendor)

    def devices_owed(self, vendor):
        """(lane w507) What is missing of THE DEVICE COLUMN'S CHECKS of VENDOR's GPU (verdict_table.release_device_gate:
        a device table of that GPU kind written for exactly the frozen commit, every release check passed); [] when it
        is there. The gate job writes it (capi_gpu_gate_job.sh CAPI_DEVICE_CHECKS; write_devices): the publish gate
        no longer finds it missing at the end."""
        return VT.release_device_gate(self.repo, self.checks, (LINKED_WORD[vendor],))

    def write_devices(self, vendor, job, dest, sub=DEVICE_DIR):
        """THE DEVICE COLUMN from a green device job's results under DEST/SUB (verdict_table.write_latest, a device
        job's write: docs/tests/latest/verdicts-<column>.tsv and logs/<column>/, refused unless every row passed) at the
        frozen commit, then read back as the publish gate reads it (devices_owed; VENDOR None: the Metal column, whose
        table the publish gate does not ask for, is only written). Nothing is executed here."""
        found = sorted(Path(dest).rglob(sub + "/verdict-table/keys.tsv"))
        if not found:
            raise Failed("no %s/verdict-table/ in the results of %s (the job did not run the device column's checks, "
                         "or could not key them: %s.log)" % (sub, job, sub))
        run_dir = found[-1].parent.parent
        sha = VT.read_keys(found[-1])[0].get("sha")
        if sha != self.checks:
            raise Failed("the device column's checks of %s ran at %s, not the frozen %s" % (
                job, str(sha)[:12], self.checks[:12]))
        rc, written = VT.write_latest(self.repo, run_dir, device_only=True)
        if rc != 0:
            raise Failed("the device column's checks of %s (%s): %s" % (job, run_dir, written))
        problems = self.devices_owed(vendor) if vendor else []
        if problems:
            raise Failed("the device table of %s after the write: %s" % (self.checks[:12], "; ".join(problems[:15])))

    # ---- THE DEVICE TABLE CARRIED (lane w506, 2026-12-19): as the fast table is (keep_fast, restore_fast). A green
    # device table is kept under devices_key (the library sets it ran beside, by the shipped bytes, and the job
    # scripts); a later freeze, or a --retool, of the same key takes it when no file a device check reads moved
    # (verdict_table.carry_device_table), with no box job. VENDOR "macos": this Mac's Metal column.
    def device_tables(self, vendor):
        """The `identical` device columns of VENDOR's GPU kind whose table in the evidence table is written for the
        checks commit (what write_devices just wrote, or restore_devices carried)."""
        kind = VT._DEVICE_TABLE_OF["metal" if vendor == "macos" else LINKED_WORD[vendor]]
        dest = self.repo / LATEST_DIR
        return [c for c in VT.device_columns_in(dest) if c.startswith(kind) and VT.column_build(c)[1] == "identical"
                and VT.read_table(dest, VT.column_table(c))[0].get("sha") == self.checks]

    def keep_devices(self, vendor, key, tag, gpu):
        """The green device tables of VENDOR at the checks commit kept in THE CARRY under KEY: each table and its logs."""
        columns = self.device_tables(vendor)
        if not key or not columns:
            return
        src = self.repo / LATEST_DIR
        with tempfile.TemporaryDirectory(dir=str(self.dir)) as stage:
            for column in columns:
                table, logs = VT.column_table(column), VT.column_logs(column).rstrip("/")
                shutil.copy2(src / table, Path(stage) / table)
                if (src / logs).is_dir():
                    shutil.copytree(src / logs, Path(stage) / logs)
            self.carry_put("devices:" + vendor, key, table=stage, tag=tag, gpu=gpu, columns=columns)

    def restore_devices(self, vendor, entry):
        """THE DEVICE TABLE carried: the kept tables and logs of ENTRY copied into this freeze's evidence table, each
        made the checks commit's by verdict_table.carry_device_table only when every row passed and no file a device
        check reads moved since the run (else every copy is removed and the device checks run). "" when carried, else
        why not."""
        dest = self.repo / LATEST_DIR
        src = Path(entry.get("table") or "")
        columns = list(entry.get("columns") or [])
        if not columns or not all((src / VT.column_table(c)).is_file() for c in columns):
            return "the kept device tables of %s are not there (%s)" % (vendor, src)
        dest.mkdir(parents=True, exist_ok=True)
        why = ""
        for column in columns:
            table, logs = VT.column_table(column), VT.column_logs(column).rstrip("/")
            shutil.copy2(src / table, dest / table)
            if (dest / logs).exists():
                shutil.rmtree(dest / logs)
            if (src / logs).is_dir():
                shutil.copytree(src / logs, dest / logs)
            why = VT.carry_device_table(self.repo, self.checks, column, str(entry.get("commit") or ""))
            if why:
                break
        if why:
            for column in columns:
                (dest / VT.column_table(column)).unlink(missing_ok=True)
                shutil.rmtree(dest / VT.column_logs(column).rstrip("/"), ignore_errors=True)
            return why
        self.state.setdefault("carried", {})["devices:" + vendor] = {k: entry.get(k) for k in (
            "key", "commit", "tag", "gpu", "at", "table", "table_sha256")}
        self.save()
        return ""

    def fast_table_path(self, vendor):
        return self.repo / LATEST_DIR / VT.column_table(self.fast_column(vendor))

    def fast_table_problems(self, vendor):
        """(lane w505, w503a's NEED 1) THE GATE'S OWN FAST TABLE: the table of VENDOR's fast column counts only when its
        bytes are the ones this freeze's gate wrote (write_fast) or carried (restore_fast), recorded in
        state["fast_tables"]. A table that a pre-freeze pass wrote (tools/ops/fast_pass.sh read: `nvidia_central.sh
        evidence` writes it for the same commit) or anything else wrote is never the gate's: its rows reach the gate
        only as rows to carry. (The table's head names no job, and its rows' job is the run each row last really ran in,
        the pass's for a row the gate carried from it: so the gate's own record decides, not the table.) [] when it
        counts."""
        path = self.fast_table_path(vendor)
        want = (self.state.get("fast_tables") or {}).get(vendor)
        if not path.is_file():
            return ["device %s: no table" % self.fast_column(vendor)]
        if not want or sha256(path) != want:
            return ["device %s: the table of %s was not written by this freeze's gate-%s (a pre-freeze fast pass or "
                    "another run wrote it): the gate's fast part runs" % (self.fast_column(vendor),
                                                                          (self.checks or "?")[:12], vendor)]
        return []

    def own_fast_table(self, vendor):
        """Record the bytes of VENDOR's fast table as this freeze's gate's own (fast_table_problems)."""
        self.state.setdefault("fast_tables", {})[vendor] = sha256(self.fast_table_path(vendor))
        self.save()

    #: check_tiers.fast_checks of the checkout, read when first asked for (fast_owed)
    _fast_checks = None

    def write_fast(self, vendor, job, dest):
        """THE FAST COLUMN from a green gate job's fast-checks/ (verdict_table.write_latest, a device job's write):
        docs/tests/latest/verdicts-<target>_fast.tsv at the frozen commit, then read back as the publish gate reads it."""
        found = sorted(Path(dest).rglob(FAST_DIR + "/verdict-table/keys.tsv"))
        if not found:
            raise Failed("no %s/verdict-table/ in the results of %s (the box job did not run the fast checks, or could "
                         "not key them: %s.log)" % (FAST_DIR, job, FAST_DIR))
        run_dir = found[-1].parent.parent
        sha = VT.read_keys(found[-1])[0].get("sha")
        if sha != self.checks:
            raise Failed("the fast checks of %s ran at %s, not the frozen %s" % (job, str(sha)[:12], self.checks[:12]))
        rc, written = VT.write_latest(self.repo, run_dir, device_only=True)
        if rc != 0:
            raise Failed("the fast checks of %s (%s): %s" % (job, run_dir, written))
        if self.fast_table_path(vendor).is_file():
            self.own_fast_table(vendor)   # (lane w505) the gate's own table: the only one fast_owed counts
        problems = self.fast_owed(vendor)
        if problems:
            raise Failed("the fast checks of %s after the write: %s" % (self.checks[:12], "; ".join(problems[:15])))

    def gate_plan(self, vendor):
        """THE CARRY of VENDOR's GPU gate (lane w501; the module note): {"columns": {column: (key, entry, why)},
        "smoke": (key, entry, why), "linked": [what is owed], "fast": [what is owed]}. A column or the smoke with an
        entry is carried from an earlier green freeze of this version; the linked rows and the fast table run unless
        the evidence table already holds them for this commit (verdict_table.py decides: linked_owed, fast_owed).
        --redo of the gate runs every part."""
        step = "gate-" + vendor
        plan = {"columns": {}}
        for c in (c for c, (src, _lib) in COLUMNS.items() if src == step):
            key = self.column_key(c)
            entry, why = self.carried("column:" + c, key, step)
            plan["columns"][c] = (key, entry, why)
        key = self.smoke_key(vendor)
        entry, why = self.carried("smoke:" + vendor, key, step)
        plan["smoke"] = (key, entry, why)
        forced = ["--redo %s" % step] if step in self.redo_steps else []
        # (audit w501a) the linked rows of an earlier commit are this commit's when verdict_table.install_gate finds
        # their keys and every file they ran over unchanged (the rows themselves travel with the frozen tree)
        plan["linked"] = forced or self.linked_owed(vendor) or self.linked_carry(vendor)
        plan["fast"] = forced or self.fast_owed(vendor)
        # (lane w507) THE DEVICE COLUMN'S CHECKS: owed until the evidence table holds this GPU's device table written
        # for exactly this commit with every release check passed (verdict_table.release_device_gate, the publish
        # gate's own rule); the job carries every row whose key did not change, so an owed table is cheap to make
        plan["devices"] = forced or self.devices_owed(vendor)
        # (lane w506) THE DEVICE TABLE of an earlier freeze, or of this freeze before a --retool, kept under
        # devices_key: offered when the table is owed; gate() restores it only when verdict_table.carry_device_table
        # finds no file a device check reads moved since it ran
        key = self.devices_key(vendor)
        entry, why = self.carried("devices:" + vendor, key, step) if plan["devices"] and not forced else \
            (None, "; ".join(forced) or "in the evidence table for this commit")
        plan["devices_carry"] = (key, entry, why)
        # (audit w501a) THE FAST TABLE of an earlier freeze, kept under fast_key: offered for this commit when the
        # table is owed; gate() restores it only when verdict_table.carry_fast_table finds no source a fast check
        # reads moved since it ran
        key = self.fast_key(vendor)
        entry, why = self.carried("fast:" + vendor, key, step) if plan["fast"] and not forced else \
            (None, "; ".join(forced) or "in the evidence table for this commit")
        plan["fast_carry"] = (key, entry, why)
        return plan

    def linked_carry(self, vendor):
        """(audit w501a) [] when every linked row of VENDOR in the evidence table was executed at this commit, or at the
        one earlier commit of this version whose gate job THE CARRY recorded (linked:<vendor>: that commit, the job's
        tag and GPU) on the vendor's gate GPU model; else why the linked rows run (a row of another GPU model, or of a
        run this tool did not record, is never carried)."""
        _head, rows = VT.read_table(self.repo / LATEST_DIR, VT.INSTALL_TABLE)
        word = LINKED_WORD[vendor]
        older = sorted({row["ran_sha"] for (kind, name), row in rows.items() if kind == "install"
                        and name in VT.LINKED_ROWS and name.endswith("-" + word) and row["ran_sha"] != self.checks})
        if not older:
            return []
        entry = (self.state.get("carry") or {}).get("linked:" + vendor) or {}
        if entry.get("version") != self.version or [entry.get("key")] != older:
            return ["the linked rows of %s were not recorded by a gate of %s (THE CARRY)" % (
                ", ".join(s[:12] for s in older), self.version)]
        if GATE_GPU[vendor] not in (entry.get("gpu") or ""):
            return ["the linked rows of %s ran on %s, not the %s gate's %s" % (
                older[0][:12], (entry.get("gpu") or "an unrecorded GPU")[:60], vendor, GATE_GPU[vendor])]
        return []

    def fast_column(self, vendor):
        """The fast column word of VENDOR's gate (sm_80_fast, gfx942_fast): its one *_fast library's target."""
        return GATE_COLUMNS[vendor][-1][len("mojolearn_core_"):]

    def fast_target(self, vendor):
        """The fast library's target of VENDOR's gate (sm_80, gfx942): fast_column without `_fast`."""
        return self.fast_column(vendor)[:-len("_fast")]

    def restore_fast(self, vendor, entry):
        """THE FAST TABLE carried (audit w501a): the kept table and logs of ENTRY copied into this freeze's evidence
        table, then verdict_table.carry_fast_table makes it this commit's only when every row passed and no source a
        fast check reads moved since the run (else the copy is removed and the fast checks run). "" when carried, else
        why not."""
        column = self.fast_column(vendor)
        dest = self.repo / LATEST_DIR
        src = Path(entry["table"])
        table, logs = VT.column_table(column), VT.column_logs(column).rstrip("/")
        if not (src / table).is_file():
            return "the kept fast table %s is not there" % (src / table)
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / table, dest / table)
        if (dest / logs).exists():
            shutil.rmtree(dest / logs)
        if (src / logs).is_dir():
            shutil.copytree(src / logs, dest / logs)
        # (lane w505) THE PROGRAM KEYS: the kept table's programs (its freeze's build) against this freeze's, per
        # program (verdict_table.py THE PROGRAM KEYS); without both, the git rule over every file a fast check reads
        then = entry.get("programs")
        now_programs = (self.state.get("fast_programs") or {}).get(self.fast_target(vendor))
        programs = (then, now_programs) if then and now_programs else None
        why = VT.carry_fast_table(self.repo, self.checks, column, str(entry.get("commit") or ""), programs=programs)
        if why:
            (dest / table).unlink()
            shutil.rmtree(dest / logs, ignore_errors=True)
            return why
        self.state.setdefault("carried", {})["fast:" + vendor] = {k: entry.get(k) for k in (
            "key", "commit", "tag", "gpu", "at", "table", "table_sha256")}
        self.own_fast_table(vendor)   # (lane w505) carried by this freeze's gate: its own table
        return ""

    def keep_fast(self, vendor, key, tag, gpu):
        """A green fast table of this freeze (write_fast wrote it) kept in THE CARRY under KEY: the table and its logs."""
        column = self.fast_column(vendor)
        src = self.repo / LATEST_DIR
        table, logs = VT.column_table(column), VT.column_logs(column).rstrip("/")
        with tempfile.TemporaryDirectory(dir=str(self.dir)) as stage:
            shutil.copy2(src / table, Path(stage) / table)
            if (src / logs).is_dir():
                shutil.copytree(src / logs, Path(stage) / logs)
            # (lane w505) with the program key fields of this freeze's build, for THE PROGRAM KEYS of a later freeze
            self.carry_put("fast:" + vendor, key, table=stage, tag=tag, gpu=gpu,
                           programs=(self.state.get("fast_programs") or {}).get(self.fast_target(vendor)))

    def carry_plan(self):
        """`--plan`'s lines on THE CARRY of the current freeze (lane w501): for every column and part, carried from
        which freeze or run, and why; the freezes set aside before this one. Reads local files only (the wheels'
        library digests, the state, the evidence table); runs and submits nothing."""
        lines = ["", "THE CARRY of %s %s (state %s):" % (self.version, (self.commit or "unfrozen")[:12],
                                                       self.state_path)]
        if self.commit and self.checks != self.commit:
            lines.append("  the frozen bytes are of %s; the checks, the gate scripts and the evidence table are of %s "
                         "(--retool)" % (self.commit[:12], self.checks[:12]))
        for f in self.state.get("freezes") or []:
            lines.append("  earlier freeze %s at %s: %s" % (str(f.get("commit"))[:12], f.get("at"), ", ".join(
                "%s %s" % (s, st.get("status")) for s, st in sorted((f.get("steps") or {}).items())) or "no step"))
        if not self.checks:
            return lines + ["  not frozen: nothing to plan"]
        lines.append("  cpu column          runs in build-linux's box job (units copied from the box's store, "
                     "changed-only priors: tools/ops/capi_release_build_job.sh)")

        def say(what, entry, why):
            lines.append("  %-19s %s" % (what, ("CARRIED: " + why) if entry else ("RUNS: " + why)))
        try:
            for vendor in GATE_COLUMNS:
                if not self.dist("linux").is_dir():
                    lines.append("  gate-%-14s RUNS: the Linux wheels are not built yet" % vendor)
                    continue
                plan = self.gate_plan(vendor)
                for c, (key, entry, why) in plan["columns"].items():
                    say("%s column" % c, entry, why)
                say("%s smoke" % vendor, plan["smoke"][1], plan["smoke"][2])
                for part in ("linked", "fast", "devices"):
                    owed = plan[part]
                    lines.append("  %-19s %s" % ("%s %s" % (vendor, part), ("RUNS: " + "; ".join(owed[:2])) if owed
                                                 else "in the evidence table for this commit"))
                if plan["fast"] and plan["fast_carry"][1]:
                    lines.append("  %-19s offered: %s (taken only when no source a fast check reads moved since: "
                                 "verdict_table.carry_fast_table)" % ("%s fast table" % vendor, plan["fast_carry"][2]))
                if plan["fast"]:
                    lines.append("  %-19s %s" % ("%s fast rows" % vendor, FR.seed(self, vendor, "gate-" + vendor)[1]))
                if plan["devices"] and plan["devices_carry"][1]:
                    lines.append("  %-19s offered: %s (taken only when no file a device check reads moved since: "
                                 "verdict_table.carry_device_table)" % ("%s device table" % vendor,
                                                                        plan["devices_carry"][2]))
                runs = any(not e for _k, e, _w in plan["columns"].values()) or not plan["smoke"][1] \
                    or plan["linked"] or (plan["fast"] and not plan["fast_carry"][1]) \
                    or (plan["devices"] and not plan["devices_carry"][1])
                lines.append("  %-19s %s" % ("gate-" + vendor, "a box job is submitted" if runs
                                             else "NO box job: every part carried"))
            if self.dist("macos").is_dir():
                key = self.column_key("metal")
                say("metal column", *self.carried("column:metal", key, "smoke-macos"))
                say("macos smoke", *self.carried("smoke:macos", self.macos_smoke_key(), "smoke-macos"))
                # (lane w507) the Metal device column's checks, beside smoke-macos on this Mac (metal_devices)
                lines.append("  %-19s %s" % ("metal devices", "in the evidence table for this commit"
                                             if self.metal_table_written() else
                                             "RUNS: the release checks beside smoke-macos on this Mac (--metal-devices)"
                                             if getattr(self.args, "metal_devices", False) else
                                             "not asked: the Apple column is gated by the core verify"))
            else:
                lines.append("  %-19s RUNS: the macOS wheel is not built yet" % "metal column")
            # (lane w525) THE CPU COLUMNS ON GITHUB'S RUNNERS (cpu-runners): carried by their key, or one run of
            # .github/workflows/cpu-column.yml on the free runner of the package's platform tag floor
            for c in CW.RT.runner_columns():
                platform = CW.RT.column_platform(c)
                if not self.dist(platform).is_dir():
                    lines.append("  %-19s RUNS: the %s wheels are not built yet" % ("%s column" % c, platform))
                    continue
                entry, why = self.carried("column:" + c, self.column_key(c), "cpu-runners")
                say("%s column" % c, entry, why if entry else "%s; %s on a free GitHub runner, the sealed %s package "
                    "(%s)" % (why, CPU_COLUMN_WORKFLOW, platform, ", ".join(
                        p.name for p in sorted(self.dist(platform).glob("*.whl")))))
        except (Owed, Failed, OSError, ValueError, KeyError, zipfile.BadZipFile, subprocess.CalledProcessError) as e:
            lines.append("  (the plan could not read this freeze's files: %s)" % e)
        lines.append("  brew, install rows  run at every freeze (the Linux build's languages, the Mac's brew, the "
                     "toolbox); a GPU gate's linked rows of an earlier freeze count when their keys and files are "
                     "this commit's (verdict_table.install_gate)")
        if self.repo == ROOT:
            lines.append("  (read in the release checkout: the frozen tree is made at the next run, and a key that "
                         "hashes a runner file may then differ)")
        return lines

    def take_carried(self, column, entry, key):
        """A carried column's evidence document and record kept as this freeze's (keep_report, keep_record), after
        checking once more that the kept files are the bytes kept under KEY; where it came from (the freeze, the box
        tag, the GPU, the kept files and their sha256) goes into state["carried"], which admit re-hashes and record
        writes into the evidence set's manifest. FAILS when the kept evidence is not what was kept."""
        if entry.get("key") != key or self.kept_sha(entry.get("report") or "") != entry.get("report_sha256"):
            raise Failed("the carried %s column's evidence (%s) is not what was kept under its key: --redo the step"
                         % (column, entry.get("report")))
        self.keep_report(column, Path(entry["report"]))
        self.keep_record(column, Path(entry.get("record") or self.rel / "no-record"))
        self.state.setdefault("carried", {})[column] = {k: entry.get(k) for k in (
            "key", "commit", "tag", "gpu", "at", "report", "report_sha256", "record", "record_sha256")}
        self.save()
