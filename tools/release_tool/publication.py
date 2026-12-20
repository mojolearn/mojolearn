# SPDX-License-Identifier: Apache-2.0
"""admit, publish, published, crates, record: the one verification's admission and what follows it
(tools/release_tool/; the command is tools/release_capi.py).

  admit       the cross-column comparison of the `identical` lanes' digests over the columns' core verify reports
              (tools/ops/core_verify_admit.py), the ledger over the records, the admitted columns joined to the
              evidence table. Refuses unless the gates ran the candidate's very wheels (evidence.gated_problems) and
              every carried part is still the kept bytes (carried_problems)
  publish     only with --publish: the release gate over every device column (tools/ops/verdict_table.py
              release_gate), then .github/workflows/release-provenance.yml (TestPyPI before PyPI, the same manifest)
  published   .github/workflows/published-check.yml over the PyPI files
  crates      only with --crates: mojolearn-sys, then mojolearn, to crates.io (permanent)
  record      the evidence set committed on the freeze branch, the tags v<version> and go/mojolearn/v<semver> on the
              frozen commit, the GitHub release made the latest, main fast-forwarded to the evidence commit

Nothing here is part of a GPU carry key: a change to publication moves no column's, smoke's or fast table's key.
"""

from .base import *  # noqa: F401,F403


def tool_digest():
    """One sha256 over every file of the release tool (TOOL_FILES: the command and this package), names and bytes, in
    name order: what the evidence set states as the tool that made it."""
    files = []
    for rel in TOOL_FILES:
        p = ROOT / rel
        files += sorted(q for q in p.rglob("*.py")) if p.is_dir() else ([p] if p.is_file() else [])
    h = hashlib.sha256()
    for p in sorted(files):
        h.update(str(p.relative_to(ROOT)).encode() + b"\0" + sha256(p).encode() + b"\n")
    return h.hexdigest()


class Publication:
    def step_admit(self):
        reports = {c: self.rel / "reports" / ("%s.json" % c) for c in COLUMNS}
        missing = [c for c, p in reports.items() if not p.is_file()]
        if missing:
            raise Owed("the core verify reports of %s" % ", ".join(missing))
        if not ADMIT_TOOL.is_file():
            raise Owed("%s does not exist yet (WIRING: lane verify-in-core)" % ADMIT_TOOL.relative_to(ROOT))
        # THE GATED BYTES (lane w501): the gates ran stage-linux's files, staged before the candidate; nothing is
        # admitted unless they are the candidate's, by sha256
        if not self.done("candidate"):
            raise Owed("the candidate is not sealed yet: the gated wheels are compared with it")
        gated = self.gated_problems()
        if gated:
            raise Failed("admit refuses: the gates did not run the candidate's Linux wheels: %s" % "; ".join(gated[:6]))
        # (audit w501a) THE CARRIED EVIDENCE, re-hashed: every column this freeze took from an earlier one is still the
        # kept bytes, and this freeze's report is those bytes; a carried pointer to a deleted or edited file refuses
        carried = self.carried_problems()
        if carried:
            raise Failed("admit refuses: carried evidence is not what was kept: %s" % "; ".join(carried[:6]))
        # (lane w506) THE FREEZE AS BYTES, hashed again: every shipped file and every library inside the wheels is
        # still what the candidate step sealed, and every column's evidence ran over a library the manifest holds
        moved = self.manifest_problems()
        if moved:
            raise Failed("admit refuses: the shipped bytes are not the frozen ones: %s" % "; ".join(moved[:6]))
        cmd = [PY, ADMIT_TOOL, "--version", self.version, "--out", self.rel / "admit.json"]
        for c, p in sorted(reports.items()):
            cmd += ["--report", "%s=%s" % (c, p)]
        run(cmd, self.rel / "logs" / "admit.log")
        ok, reasons = self.ledger()
        if not ok:
            raise Failed("the release ledger over the core verify records: " + "; ".join(reasons)[:600])
        # the admitted columns join THE EVIDENCE TABLE of the frozen commit (its `verify <column>` rows; every other row
        # and log kept), which the publish step's gate reads over every column
        rc, line = VT.add_columns(self.repo, reports, self.checks)
        if rc != 0:
            raise Failed("the evidence table with the admitted columns: %s" % line)
        return "every identical lane agrees across %s; ledger %s passed; the columns joined %s/verdicts.tsv" % (
            ", ".join(sorted(reports)), self.rel / "ledger.json", LATEST_DIR)

    def carried_problems(self):
        """(audit w501a) What is wrong with the evidence this freeze CARRIED (state["carried"]): for a column, its kept
        report and record must still be there with the sha256 kept, this freeze's reports/<column>.json must be those
        bytes, and THE CARRY must still hold the entry under the column's key now; for the fast table, its kept table;
        a carried part's entry must be of this version and green (an entry exists only for a green run). [] when all
        hold (or nothing was carried)."""
        problems = []
        carry = self.state.get("carry") or {}
        for part, info in sorted((self.state.get("carried") or {}).items()):
            name = part if ":" in part else "column:" + part
            entry = carry.get(name) or {}
            if not entry or entry.get("version") != self.version or entry.get("key") != info.get("key"):
                problems.append("%s: no green %s of %s under the key it was carried with" % (part, name, self.version))
                continue
            for f in ("report", "record", "table"):
                if info.get(f) and (not Path(info[f]).exists() or self.kept_sha(info[f]) != info.get(f + "_sha256")):
                    problems.append("%s: the kept %s %s is gone or changed" % (part, f, info[f]))
            if part in COLUMNS:
                if info.get("key") != self.column_key(part):
                    problems.append("%s: its key moved since it was carried" % part)
                mine = self.rel / "reports" / ("%s.json" % part)
                if not mine.is_file() or sha256(mine) != info.get("report_sha256"):
                    problems.append("%s: reports/%s.json is not the carried evidence" % (part, part))
        return problems

    def manifest_problems(self):
        """THE FREEZE AS BYTES, checked (lane w506; Andrew, 2026-12-19: "nothing admitted or published on evidence whose
        content is not proven to be shipped content"): what differs between state["freeze_manifest"] (the candidate
        step's: every file a user receives and every library inside the wheels, by sha256) and the files now, hashed
        again. [] when the shipped bytes are the frozen ones."""
        sealed = self.state.get("freeze_manifest") or {}
        if not sealed.get("files"):
            # a candidate sealed before the manifest existed: its staged files are held by gated_problems and
            # staged_changes (state gate_assets, by sha256); every candidate this tool seals writes the manifest
            return []
        problems = []
        present = {name: self.rel / where for name, where in (sealed.get("paths") or {}).items()
                   if (self.rel / where).is_file()}
        hashes = asset_hashes(list(present.values())) if present else {}
        for name, want in sorted(sealed["files"].items()):
            p = present.get(name)
            if p is None:
                problems.append("%s is gone" % name)
            elif hashes[p] != want:
                problems.append("%s is %s, the manifest's is %s" % (name, hashes[p][:12], want[:12]))
        # every library inside the wheels, unpacked and hashed again: the bytes each column's evidence names (a gate's
        # read compares the library its job verified with the wheels' own columns.json, read_gate) are still shipped
        for platform in ("linux", "macos"):
            now_files = dict(self.library_files(platform))
            was = (sealed.get("libraries") or {}).get(platform) or {}
            problems += ["the %s library %s is not the manifest's" % (platform, f) for f in sorted(set(was) | set(now_files))
                         if was.get(f) != now_files.get(f)]
        return problems

    def ledger(self):
        """THE LEDGER over the new records (tools/release_core_columns.py): a row per column (its evidence document
        complete, of this version, identical, of its device) and the admission's row (ADMITTED, every column in it,
        each document still the bytes it admitted). Written to ledger.json; (ok, reasons)."""
        reports = {c: self.rel / "reports" / ("%s.json" % c) for c in COLUMNS}
        rows = CC.ledger(self.version, reports, self.rel / "admit.json", required=tuple(COLUMNS))
        (self.rel / "ledger.json").write_text(json.dumps(rows, indent=1, sort_keys=True) + "\n")
        return CC.ready(rows)

    # ---- publication
    def gh_run(self, workflow, inputs, log):
        """A channel workflow dispatched and watched to its end. It runs from THE CHANNEL REF (channels.py: the
        current tooling on release/<version>-channels), never from the candidate tag's commit: what it publishes is
        named by its inputs and proven by the seal, so a fix to the workflow is dispatched again with nothing frozen
        or verified again. A red run is the channel's, [infrastructure]: `--retry` runs it again from the seal."""
        ref = self.push_channel_ref()
        cmd = ["gh", "workflow", "run", workflow, "--repo", REPO, "--ref", ref]
        for k, v in inputs.items():
            cmd += ["-f", "%s=%s" % (k, v)]
        run(cmd, log)
        time.sleep(10)
        run(["gh", "run", "list", "--repo", REPO, "--workflow", workflow, "--branch", ref,
             "--event", "workflow_dispatch", "--limit", "1", "--json", "databaseId"], log.with_suffix(".list.log"))
        ids = json.loads(log.with_suffix(".list.log").read_text() or "[]")
        if not ids:
            raise Failed("no %s run found on %s" % (workflow, ref), kind="infrastructure")
        run_id = str(ids[0]["databaseId"])
        rc = run(["gh", "run", "watch", run_id, "--repo", REPO, "--exit-status"], log.with_suffix(".watch.log"),
                 check=False)
        if rc != 0:
            raise Failed("%s run %s did not pass (%s). The sealed artifacts and their verification stand: fix the "
                         "channel and run the step again" % (workflow, run_id, log.with_suffix(".watch.log")),
                         kind="infrastructure")
        return run_id

    # (byte_lm_receipt, the byte-LM evidence gate's receipt uploaded with the candidate, went 2026-12-15: the 128-step
    # byte LM is the release check tests/native/release_byte_lm_check.mojo, a native check of the release tier, so
    # VT.release_gate below requires it passed for the frozen commit with every other native check)

    def step_publish(self):
        target = self.args.publish
        if not target:
            return "skipped (no --publish)"
        if self.sealed():
            # SEALED (channels.py THE SEAL): the gate below passed once, for these artifacts and this evidence. A
            # rerun of this step is a channel being published or retried: the seal is hashed again and no gate runs
            broken = self.seal_problems()
            if broken:
                raise Failed("the sealed candidate %s is not what was sealed: %s" % (
                    self.candidate_tag, "; ".join(broken[:6])))
            return self.publish_channels(target)
        for s in ("audit", "smoke-macos", "candidate", "toolbox", "gate-nvidia", "gate-amd", "admit"):
            if not self.done(s):
                raise Owed("%s has not passed: nothing is published before every gate and the verification" % s)
        # (audit w501a) the gated bytes and the carried evidence read again: admit's refusals hold at publication too (a
        # step redone between the two is not passed over); (lane w505) and each fast table is still the gate's own
        again = self.gated_problems() + self.carried_problems() + self.manifest_problems() + [
            p for vendor in GATE_COLUMNS for p in self.fast_owed(vendor)]
        if again:
            raise Failed("the release gate blocks publication: %s" % "; ".join(again[:6]))
        # the ledger read again from the records themselves (a step's "done" is not the evidence)
        ok, reasons = self.ledger()
        if not ok:
            raise Failed("the release ledger blocks publication: " + "; ".join(reasons)[:600])
        # THE RELEASE GATE over every device column (tools/ops/verdict_table.py release_gate): the evidence table of
        # exactly the frozen commit, with every native check, the C program's replay of every case, the nine
        # languages' forms rows, every unit's verify on the CPU and the admitted columns cpu, metal, cuda, ptx and hip
        # passed, and each language's install check of this release's package executed at the frozen commit over these
        # very wheels (verdict_table.install_gate with the digest of dist/linux/SHA256SUMS; AGENTS.md part 2 "One
        # install check per language at the release"; build-linux wrote the rows), the brew row of the macOS wheel
        # (the digest of dist/macos/SHA256SUMS; smoke-macos wrote it), and the MATLAB toolbox's row, made of the
        # candidate's native archives (the digest of NATIVE-SHA256SUMS; .github/workflows/matlab-toolbox.yml's result,
        # written with `verdict_table.py install --unit mltbx`: docs/release/MATLAB.md). No waiver.
        # DEVICES (2026-12-15): the release checks' rows of the device tables too, each passed for the frozen commit
        # (verdict_table.release_device_gate; the GPU columns of the byte LM, the pretrained network, the tokenizer and
        # the tree import); the gates wrote those tables in their own box jobs (lane w507: write_devices)
        # (lane w506) for THE CHECKS COMMIT (state.checks: the frozen commit unless a --retool moved it): the table, its
        # rows' keys and the gate are that commit's; what it gates is the frozen bytes, by their sha256
        ok, problems = VT.release_gate(self.repo, self.checks, tuple(COLUMNS), install=self.linux_artifacts(),
                                       brew=self.macos_artifacts(), native=self.native_artifacts(), devices=True)
        if not ok:
            raise Failed("the release gate blocks publication (%s/verdicts.tsv; %d items): %s" % (
                LATEST_DIR, len(problems), "; ".join(problems[:15])
                + ("; and %d more" % (len(problems) - 15) if len(problems) > 15 else "")))
        # THE SEAL (channels.py; tools/ops/release_seal.py): the gated tables travel WITH the candidate, and with them
        # release-seal.json, which names every shipped file and every table by sha256 and says the gate passed. A
        # channel's workflow proves the seal and the bytes it uploads; it runs no gate of its own, so a dispatch by hand
        # publishes nothing that was not sealed, and a fix to a channel needs no new freeze
        directory = self.repo / LATEST_DIR
        self.seal_candidate([directory / "verdicts.tsv", directory / VT.INSTALL_TABLE,
                             *(directory / VT.column_table(c) for c in VT.device_columns_in(directory))])
        return self.publish_channels(target)

    def publish_channels(self, target):
        """After the seal: TestPyPI's rehearsal (`--publish testpypi`), or, for PyPI, THE READINESS GATE of every
        channel (channels.readiness_gate: nothing is published anywhere unless every row is green or held) and then
        the first channel: the tail on GitHub (--tail, tail.py) or the PyPI upload from this Mac."""
        if target == "testpypi":
            return self.publish_upload("testpypi")
        # THE RECORDS COMMIT (channels.records_commit), once, right after the seal: the Julia package's record
        # of the sealed archives on one commit, which the tags will be put on (the R package has none: it reads each
        # release's manifest, release_manifest below)
        self.records_commit()
        line = self.readiness_gate()
        if "pypi" in (self.state.get("held") or {}):
            raise Owed("PyPI is held back (--hold): nothing that follows it is published; %s" % line)
        # THE TAIL ON GITHUB (lane w506; tail.py): with --tail the rest (PyPI, the published check, the crates, the
        # record, the channels) is handed to .github/workflows/release-tail.yml in one dispatch and read on a rerun
        if getattr(self.args, "tail", False):
            return self.tail()
        return "%s; %s" % (self.publish_upload(target), line)

    def publish_upload(self, target):
        """The upload itself, from the seal: release-provenance.yml on the channel ref. Runs on this Mac, or on a
        runner as the tail's first stage (tail.py). TESTPYPI IS A REHEARSAL (Andrew, 2026-12-19; on that day TestPyPI's
        own 100 MiB limit refused two wheels inside the path to PyPI and held the release): it is never a step of the
        PyPI path; its workflow leaves out the files over its limit with a plain line; whatever it answers is
        recorded in the state and this step is done. A PyPI upload already made is not made again: the workflow
        skips a file the index holds, and the published check compares every file on PyPI with the seal."""
        inputs = {"publish": target, "candidate_tag": self.candidate_tag,
                  "manifest_sha256": self.state["manifest_sha256"],
                  "seal_sha256": (self.state.get("seal") or {}).get("sha256", "")}
        log = self.rel / "logs" / ("publish-%s.log" % target)
        if target == "testpypi":
            try:
                run_id = self.gh_run("release-provenance.yml", inputs, log)
                self.state["testpypi"] = dict(manifest_sha256=inputs["manifest_sha256"], run_id=run_id, result="green")
            except Failed as e:
                self.state["testpypi"] = dict(manifest_sha256=inputs["manifest_sha256"], result=str(e)[:400])
            self.save()
            return "TestPyPI rehearsal: %s (a rehearsal: it holds nothing back)" % self.state["testpypi"].get("result")
        run_id = self.gh_run("release-provenance.yml", inputs, log)
        return "published to %s (run %s)" % (target, run_id)

    def step_published(self):
        if self.args.publish != "pypi":
            return "skipped (not published to PyPI)"
        if not self.done("publish") or self.state["steps"]["publish"].get("publish") != "pypi":
            raise Owed("PyPI publication has not passed")
        run_id = self.gh_run("published-check.yml", {"version": self.version, "candidate_tag": self.candidate_tag},
                             self.rel / "logs" / "published.log")
        return "published check passed (run %s)" % run_id

    def crates_published(self):
        """The crates of this release already on crates.io (state["crates"]: written after each `cargo publish`)."""
        rec = self.state.get("crates") or {}
        return list(rec.get("published") or []) if rec.get("version") == self.version else []

    def crates_index_lists(self, crate, version):
        """True when crates.io's sparse index lists VERSION of CRATE (its file: <2 letters>/<2 letters>/<name> for a
        name of four letters or more), the index cargo resolves `=VERSION` from."""
        import urllib.request
        url = "%s/%s/%s/%s" % (CRATES_INDEX, crate[:2], crate[2:4], crate)
        try:
            with urllib.request.urlopen(url, timeout=30) as fh:
                lines = fh.read().decode("utf-8", "replace").splitlines()
        except OSError:
            return False
        return any(json.loads(ln).get("vers") == version for ln in lines if ln.strip())

    def step_crates(self):
        """THE RUST CRATES ON crates.io (docs/release/RUST.md), only when asked: `--crates` with `--publish pypi`, and
        a credential cargo can find itself (cargo_credential_source: CARGO_REGISTRY_TOKEN in the environment, or a
        credential provider of cargo's own configuration such as the macOS Keychain; this tool never reads, prints or
        stores the token: only cargo does). From a clean worktree of the
        frozen commit (cargo packs what git holds there): mojolearn-sys first, then crates.io's index is read until it
        lists that version, then mojolearn, which requires exactly it. `--no-verify`: these crates were packed and built
        from scratch at the frozen commit by the rust install check (`cargo publish --dry-run --workspace`, over the
        release's native archive), whose row the publish gate required; the sources are the same (only the Cargo.lock
        cargo writes into each .crate is resolved again), so they are not built again ("every check runs once per
        content"), and the Mac needs no library for this step. A published version is permanent (never overwritten or
        deleted; only yanked), so this comes after the PyPI publication and its check. Resumable: each crate is
        recorded as published as soon as cargo says so, and a recorded crate is not sent again; a crate whose version
        crates.io already has (a run stopped between the upload and the record) fails its `cargo publish`, which is
        read as published only on cargo's or crates.io's words for that or when the index lists the version."""
        if not getattr(self.args, "crates", False):
            return "skipped (no --crates: the Rust crates are published only when asked, docs/release/RUST.md)"
        if "crates" in (self.state.get("held") or {}):
            return "skipped (held back: %s)" % self.state["held"]["crates"]
        if self.args.publish != "pypi" or not self.done("published"):
            raise Owed("the crates go to crates.io after the PyPI publication and its check (published, --publish "
                       "pypi): a crates.io version is permanent")
        if not cargo_credential_source():
            raise Owed("no crates.io credential for cargo: CARGO_REGISTRY_TOKEN is not in the environment, cargo's "
                       "home holds no credentials.toml, and its config.toml names no credential provider beside "
                       "cargo:token (docs/release/RUST.md)")
        if not shutil.which("cargo"):
            raise Failed("no cargo on PATH (the crates are published with `cargo publish`)", kind="dependency")
        try:
            version = CV.cargo_version(self.version)
        except ValueError as e:
            raise Failed(str(e))
        tree = self.rel / "crates-tree"
        if tree.exists():
            git("worktree", "remove", "--force", str(tree), check=False)
            shutil.rmtree(tree, ignore_errors=True)
        git("worktree", "add", "--detach", str(tree), self.commit)
        try:
            for crate in CRATES:
                if crate in self.crates_published():
                    continue
                if crate != CRATES[0]:
                    # the crate before it must be in the index cargo resolves from (cargo publish waits for it too,
                    # but only for a while): read it for up to ten minutes
                    deadline = time.time() + 600
                    while not self.crates_index_lists(CRATES[0], version):
                        if time.time() > deadline:
                            raise Owed("crates.io's index does not list %s %s yet: run the step again" % (
                                CRATES[0], version))
                        time.sleep(15)
                log = self.rel / "logs" / ("crates-%s.log" % crate)
                rc = run(["cargo", "publish", "-p", crate, "--no-verify"], log, check=False, cwd=tree / "rust")
                text = log.read_text(errors="replace")
                # a failed publish of a version crates.io already has (an earlier upload whose record was lost, or an
                # upload that went through before the connection failed) is published: cargo's or crates.io's own words
                # for it ("crate <name>@<v> already exists on crates.io index", "... is already uploaded"), else the
                # index itself. Any other failure (a refused manifest, a network error before the upload) stops here
                if rc != 0 and not ("already exists on crates.io" in text or "is already uploaded" in text
                                    or self.crates_index_lists(crate, version)):
                    raise Failed("cargo publish -p %s failed (rc %d, %s): %s" % (
                        crate, rc, log, " | ".join(text.splitlines()[-5:])))
                self.state["crates"] = {"version": self.version, "cargo_version": version,
                                        "published": self.crates_published() + [crate]}
                self.save()
        finally:
            git("worktree", "remove", "--force", str(tree), check=False)
        return "crates.io: %s %s (permanent; logs %s)" % (" and ".join(CRATES), version, self.rel / "logs")

    def step_record(self):
        if self.args.publish != "pypi":
            return "skipped (not published to PyPI)"
        if not self.done("published") or self.state["steps"]["published"].get("publish") != "pypi":
            raise Owed("the PyPI installation check has not passed")
        # A failure in the last GitHub edit happens AFTER both tags have been pushed.
        # Retrying record must not write the evidence or create the same tags again.
        receipt = self.state.get("tags_pushed", {})
        if receipt.get("commit") != self.commit or receipt.get("tag") != self.candidate_tag:
            summary = self.record_and_tag()
            # (audit w505a) the evidence commit (the frozen tree's HEAD right after record_and_tag committed and pushed
            # it to the freeze branch): what move_main fast-forwards main to, also on a rerun
            receipt = dict(commit=self.commit, tag=self.candidate_tag, summary=summary,
                           evidence=self.repo_git("rev-parse", "HEAD"))
            self.state["tags_pushed"] = receipt
            self.save()
        released = self.version_release()
        moved = self.move_main()
        # the R package's branch in this repository (channels.publish_r_branch: what R-universe builds), and the
        # Homebrew tap, pushed by this machine with its own login once the tag exists (channels.machine_channels;
        # nothing on a runner of the tail, which leaves both to this machine: tail.tail_read)
        pushed = "; ".join(x for x in (self.publish_r_branch(), self.machine_channels()) if x)
        return "%s; %s; %s%s" % (receipt["summary"], released, moved, "; " + pushed if pushed else "")

    def version_release(self):
        """THE GITHUB RELEASE ON THE VERSION TAG (lane w506, 2026-12-19): the release `v<version>`, the latest, with the
        MATLAB toolbox attached. MATLAB's File Exchange lists only GitHub releases whose tag is a version: with 0.9.1
        under release-candidate-0.9.1-<commit> it went on showing "Latest release: v0.8.8". The toolbox file is the
        sealed candidate's own (downloaded from it; the candidate stays as it is, sealed, with every other file: the
        wheels, the archives the other channels' addresses name, the formula, the evidence). Made once: a release
        that is there is left as it is. FAILS (infrastructure: retry the record step) when GitHub refuses."""
        tag = "v" + self.version
        log = self.rel / "logs" / "release-final.log"
        folder = self.rel / "version-release"
        folder.mkdir(parents=True, exist_ok=True)
        there = self.release_assets(tag)
        if there is not None:
            # a release made before its manifest was attached (a rerun after a refused upload) gets it now
            if NA.MANIFEST_NAME not in there:
                manifest = self.release_manifest(folder)
                if run(["gh", "release", "upload", tag, str(manifest), "--repo", REPO], log, check=False):
                    raise Failed("the release %s is on GitHub without %s, and the upload was refused. See "
                                 "release-final.log and retry the record step" % (tag, NA.MANIFEST_NAME),
                                 kind="infrastructure")
            return "the release %s is on GitHub; %s" % (tag, self.manifest_published(folder))
        run(["gh", "release", "download", self.candidate_tag, "--repo", REPO, "--pattern", "*.mltbx", "--dir", folder,
             "--clobber"], self.rel / "logs" / "release-final-download.log", check=False)
        files = sorted(folder.glob("*.mltbx"))
        if not files:
            raise Failed("tags pushed; the candidate %s holds no .mltbx for the release %s (the toolbox step). See "
                         "release-final-download.log and retry the record step" % (self.candidate_tag, tag),
                         kind="infrastructure")
        files.append(self.file_exchange_text(folder))
        files.append(self.release_manifest(folder))
        rc = run(["gh", "release", "create", tag, "--repo", REPO, "--verify-tag", "--latest",
                  "--title", "Mojolearn %s" % self.version, "--notes",
                  "Mojolearn %s. The MATLAB toolbox is attached here, with %s (the text for the toolbox's File "
                  "Exchange page), and %s: the manifest of this release's native "
                  "archives (which library it is, and the sha256 of each archive), which the R package's "
                  "install_mojolearn() reads. The Python wheels, the native archives, the Homebrew formula and the "
                  "release's evidence are the files of %s, sealed." % (
                      self.version, FX.NAME, NA.MANIFEST_NAME, self.candidate_tag), *files], log, check=False)
        if rc:
            raise Failed("tags pushed, but GitHub promotion failed. See release-final.log and retry the record step",
                         kind="infrastructure")
        return "the release %s is on GitHub with %s, the latest; %s" % (
            tag, ", ".join(p.name for p in files), self.manifest_published(folder))

    def file_exchange_text(self, folder):
        """THE FILE EXCHANGE DESCRIPTION of this release (tools/ops/file_exchange.py), written in FOLDER from the
        frozen tree's matlab/README.md: the MATLAB text for the "Custom" description of the toolbox's File Exchange
        page (its "GitHub README" choice shows the repository's README, which is Python's). Returns the file."""
        try:
            text = FX.description((self.repo / "matlab" / "README.md").read_text(), self.version)
        except (OSError, ValueError) as e:
            raise Failed("the File Exchange description could not be written: %s" % e)
        out = Path(folder) / FX.NAME
        out.write_text(text)
        return out

    # ---- THE RELEASE MANIFEST (Andrew, 2026-12-19: the R package pins no library release; docs/release/R.md)
    def release_assets(self, tag):
        """{file name: its sha256 as GitHub computed it ("" when GitHub gives none)} of the release TAG, None when
        there is no such release. One request (the releases API: each asset's `digest`)."""
        got = subprocess.run(["gh", "api", "repos/%s/releases/tags/%s" % (REPO, tag)], capture_output=True, text=True)
        if got.returncode != 0:
            if "404" in (got.stderr or "") or "Not Found" in (got.stdout or ""):
                return None
            raise Failed("GitHub did not answer for the release %s: %s" % (tag, (got.stderr or "").strip()[-200:]),
                         kind="infrastructure")
        try:
            assets = json.loads(got.stdout).get("assets") or []
        except ValueError as e:
            raise Failed("GitHub's answer for the release %s is not JSON (%s)" % (tag, e), kind="infrastructure")
        return {a.get("name", ""): (a.get("digest") or "").replace("sha256:", "") for a in assets}

    def release_manifest(self, folder):
        """THE MANIFEST of this release (tools/ops/native_archive.py manifest), written in FOLDER: from the sealed
        candidate's own NATIVE-SHA256SUMS (a small file of the candidate release; its archives were checked against
        it when the candidate was sealed, and stay where they are: no archive is downloaded or uploaded here), the
        candidate's download address, this frozen tree's C API version and schema hash, and the `earlier` lines of
        the manifest of the release that is the latest now (none when that release has no manifest: the first
        release with one starts the list). Returns the file."""
        logs = self.rel / "logs"
        sums = folder / "NATIVE-SHA256SUMS"
        run(["gh", "release", "download", self.candidate_tag, "--repo", REPO, "--pattern", "NATIVE-SHA256SUMS",
             "--dir", folder, "--clobber"], logs / "release-manifest-download.log", check=False)
        want = self.state.get("native_sha256")
        if not sums.is_file() or (want and sha256(sums) != want):
            raise Failed("the candidate %s gave no NATIVE-SHA256SUMS, or not the sealed one (%s). See "
                         "release-manifest-download.log and retry the record step" % (self.candidate_tag, want),
                         kind="infrastructure")
        earlier = folder / "earlier" / NA.MANIFEST_NAME
        if earlier.exists():
            earlier.unlink()
        latest = subprocess.run(["gh", "api", "repos/%s/releases/latest" % REPO], capture_output=True, text=True)
        if latest.returncode != 0 and "404" not in (latest.stderr or "") and "Not Found" not in (latest.stdout or ""):
            raise Failed("GitHub did not answer for the latest release (the manifest's earlier releases come from "
                         "it): %s" % (latest.stderr or "").strip()[-200:], kind="infrastructure")
        before = json.loads(latest.stdout) if latest.returncode == 0 else {}
        args = []
        if any(a.get("name") == NA.MANIFEST_NAME for a in before.get("assets") or []):
            run(["gh", "release", "download", before["tag_name"], "--repo", REPO, "--pattern", NA.MANIFEST_NAME,
                 "--dir", earlier.parent, "--clobber"], logs / "release-manifest-earlier.log", check=False)
            if not earlier.is_file():
                raise Failed("the latest release %s lists %s but it did not download. See "
                             "release-manifest-earlier.log and retry the record step" % (
                                 before["tag_name"], NA.MANIFEST_NAME), kind="infrastructure")
            args = ["--earlier", earlier]
        out = folder / NA.MANIFEST_NAME
        run([PY, "tools/ops/native_archive.py", "manifest", "--sums", sums, "--url-base",
             "https://github.com/%s/releases/download/%s" % (REPO, self.candidate_tag), "--out", out, *args],
            logs / "release-manifest.log", cwd=self.repo)
        return out

    def manifest_published(self, folder):
        """THE PUBLISHED MANIFEST AGAINST THE PUBLISHED FILES: the manifest downloaded from the release v<version>,
        and every archive it names compared with the candidate release's own file by the sha256 GitHub computed of
        it (the releases API's `digest`; no archive is downloaded). A file the candidate does not hold, or one whose
        digest is another, FAILS (the R package would refuse it too). Returns one line."""
        tag = "v" + self.version
        got = folder / "published"
        run(["gh", "release", "download", tag, "--repo", REPO, "--pattern", NA.MANIFEST_NAME, "--dir", got,
             "--clobber"], self.rel / "logs" / "release-manifest-published.log", check=False)
        path = got / NA.MANIFEST_NAME
        if not path.is_file():
            raise Failed("the release %s did not give back its %s. See release-manifest-published.log and retry the "
                         "record step" % (tag, NA.MANIFEST_NAME), kind="infrastructure")
        text = path.read_text()
        entries = NA.manifest_entries(text)
        if not entries or entries[0][0] != self.version:
            raise Failed("the %s on the release %s is not this version's (%s)" % (
                NA.MANIFEST_NAME, tag, entries[0][0] if entries else "no release line"))
        named = [ln.split(None, 1) for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
        held = self.release_assets(self.candidate_tag) or {}
        bad = ["%s (%s)" % (n.strip(), "not a file of %s" % self.candidate_tag if n.strip() not in held else
                            "GitHub's sha256 is %s" % held[n.strip()])
               for h, n in named if n.strip() not in held or (held[n.strip()] and held[n.strip()] != h)]
        if bad or not named:
            raise Failed("the published manifest of %s does not match the published archives: %s" % (
                tag, "; ".join(bad) or "it names no archive"))
        unknown = sum(1 for _h, n in named if not held[n.strip()])
        return "its manifest names %d archives of %s, each with the sha256 GitHub holds%s" % (
            len(named), self.candidate_tag, " (%d without a digest from GitHub)" % unknown if unknown else "")

    def move_main(self):
        """MAIN MOVES HERE AND NOWHERE ELSE IN THIS TOOL (lane w505; AGENTS.md "Main moves only to a commit whose CPU
        run is green", 2026-12-18). The freeze works from the integration branch (freeze-commit pushes HEAD to its own
        branch and the freeze branch; it never touches main), and after the publication main is moved, FAST-FORWARD
        ONLY, to the evidence commit on the freeze branch: the frozen commit (its release run green, every gate passed)
        plus docs/tests/latest/ and the evidence set, so main's tip is that evidence's own commit. A push git refuses
        (main has commits the freeze branch lacks) moves nothing and leaves the step OWED, naming the branch to merge by
        hand (rule files and plans may be on main: AGENTS.md); a rerun tries again and repeats nothing else (the tags and
        the evidence commit are recorded). Never a force push."""
        moved = self.state.get("main_moved") or {}
        branch = self.freeze_branch
        if moved.get("commit") == self.commit:
            return "main at %s (the evidence commit of %s)" % (moved.get("to", "?")[:12], branch)
        # (audit w505a) THE EVIDENCE COMMIT as the record step made it (its receipt), never the frozen tree's HEAD: a
        # rerun of the record step after a refused fast-forward runs ensure_tree first, which finds the tree one commit
        # past the frozen commit and moves it back, so HEAD would have pushed main to the frozen commit WITHOUT the
        # evidence. A receipt without it (written before) takes the freeze branch's tip on origin. Either way the tip
        # must descend from the frozen commit
        tip = (self.state.get("tags_pushed") or {}).get("evidence") or ""
        if not tip:
            listed = git("ls-remote", "origin", "refs/heads/" + branch, check=False).split()
            tip = listed[0] if listed else ""
        if not re.fullmatch(r"[0-9a-f]{40}", tip) or subprocess.run(
                ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", self.commit, tip]).returncode != 0:
            raise Failed("main was NOT moved: the evidence commit of %s (%s) is not known or does not descend from the "
                         "frozen %s" % (branch, tip[:12] or "none", self.commit[:12]))
        try:
            git("push", "-q", "origin", "%s:refs/heads/main" % tip)
        except subprocess.CalledProcessError as e:
            # (audit w505a) after the hand merge this message asks for, origin's main HOLDS the evidence commit and a
            # push of it would move main back (refused for ever): read origin's main and take that as moved
            try:
                git("fetch", "-q", "origin", "+refs/heads/main:refs/remotes/origin/main")
                held = subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", tip,
                                       "refs/remotes/origin/main"]).returncode == 0
            except subprocess.CalledProcessError:
                held = False
            if held:
                self.state["main_moved"] = dict(commit=self.commit, to=tip, at=now(), merged=True)
                self.save()
                return "main already holds the evidence commit %s of %s (merged by hand)" % (tip[:12], branch)
            raise Owed("published and tagged; main was NOT moved: the fast-forward of main to %s (%s) was refused (%s). "
                       "Merge %s into main by hand (never a force push), then rerun the record step" % (
                           tip[:12], branch, ((e.stderr or "") if isinstance(e.stderr, str) else "").strip()[-200:],
                           branch))
        self.state["main_moved"] = dict(commit=self.commit, to=tip, at=now())
        self.save()
        return "main fast-forwarded to %s (the evidence commit of %s)" % (tip[:12], branch)

    def record_and_tag(self):
        # THE RELEASE EVIDENCE SET (tools/release_evidence_set.py): the core records of the one verification (every
        # column's evidence document, the admission, the ledger, the references' summary), the audit, the sums and
        # the steps, at the one fixed directory, written only when the records still pass the ledger
        import release_evidence_set as ES
        # (lane w501) in THE FROZEN TREE, on the freeze branch: the evidence commit's parent is the frozen commit, and a
        # commit on the release checkout's branch meanwhile changes nothing here; step_record then fast-forwards main to
        # this evidence commit (move_main)
        out = self.repo / ES.EVIDENCE_DIR
        if self.repo != ROOT:
            # (lane w506) AN EVIDENCE COMMIT ALREADY ON THE FREEZE BRANCH (a try that stopped after its push, on a
            # runner that is gone: tail.py): this tree's HEAD is put on it, the files left as they are, so what this
            # try writes is committed on top and its push is a fast-forward (never a second, diverging evidence commit)
            listed = git("ls-remote", "origin", "refs/heads/" + self.freeze_branch, check=False).split()
            tip = listed[0] if listed else ""
            if re.fullmatch(r"[0-9a-f]{40}", tip) and tip != self.repo_git("rev-parse", "HEAD"):
                git("fetch", "-q", "origin", self.freeze_branch, check=False)
                if self.evidence_on(self.repo, git("rev-parse", self.checks + "^{commit}"), tip):
                    self.repo_git("reset", "-q", "--soft", tip)
            # (lane w506) THE RECORDS COMMIT (channels.records_commit) IS NOT UNDER THE EVIDENCE COMMIT. It is a commit
            # beside the verified source, a child of the checks commit, and the tags below go on it; the evidence
            # commit stays a child of the checks commit and is what main moves to. So main, and the next release's
            # source, never hold one release's archive addresses: the Julia package in the tree stays as the
            # source wrote it, and each release's record lives under its own tag
        try:
            manifest = ES.write_set(self.evidence_context(), self.repo)
        except ES.EvidenceError as e:
            raise Failed(str(e))
        self.repo_git("add", "-A", str(out))
        # the release run's logs and verdict table (docs/tests/latest/, written after the freeze: AGENTS.md "Test
        # results in the repository: the latest release run only"), committed with the evidence
        self.repo_git("add", "-A", LATEST_DIR)
        # (the byte-LM record's re-check went 2026-12-15 with verification/records/byte_lm: its run is the release
        # check release_byte_lm_check, a row of docs/tests/latest/ added above)
        # (audit w501a) a record step retried after its commit and before its push commits nothing new (git commit with
        # nothing staged fails): the commit is made only when something is staged
        if subprocess.run(["git", "-C", str(self.repo), "diff", "--cached", "--quiet"]).returncode != 0:
            self.repo_git("commit", "-q", "-m", "Release evidence for %s" % self.version)
        try:
            if self.repo == ROOT:
                git("push", "-q", "origin", "HEAD")
            else:
                self.repo_git("push", "-q", "origin", "HEAD:refs/heads/%s" % self.freeze_branch)
        except subprocess.CalledProcessError as e:
            # (audit w505a) the retry keeps the tree with its evidence commit (ensure_tree evidence_on) and commits
            # nothing new
            raise Failed("the evidence commit was not pushed to %s: %s; retry the record step" % (
                self.freeze_branch, ((e.stderr or "") if isinstance(e.stderr, str) else "").strip()[-300:]),
                kind="infrastructure")
        # the release's tag and THE GO MODULE's (docs/release/GO.md: github.com/mojolearn/mojolearn/go/mojolearn lives
        # in the repository's go/mojolearn, so its versions are the tags go/mojolearn/v<semver>), both on the frozen
        # commit, pushed together. Once anyone fetches a Go tag, the Go module proxy and the checksum database keep its
        # contents for ever: a tag is never moved, deleted or reused, a fix is a new version. --atomic: both tags land
        # or neither (never the release's tag without the module's)
        # (lane w506) ON THE RECORDS COMMIT when there is one (channels.release_ref_commit): the frozen commit plus only
        # Julia's record of the sealed archives, so the tag carries it for the Julia Registrator (and is the ref the
        # R jobs build from when the R package changed); the Go module's directory is the same bytes on both commits
        go_tag = go_module_tag(self.version)
        target = self.release_ref_commit()
        for t in ("v" + self.version, go_tag):
            # (audit w505a) a retry after a failed push finds its own local tags: taken when they name the release's
            # commit; a tag of another commit is never moved
            have = git("rev-parse", "-q", "--verify", "refs/tags/%s^{commit}" % t, check=False)
            if have and have != git("rev-parse", target + "^{commit}"):
                raise Failed("the tag %s exists at %s, not the release's %s: never moved" % (t, have[:12], target[:12]))
            if not have:
                git("tag", t, target)
        try:
            git("push", "-q", "--atomic", "origin", "v" + self.version, go_tag)
        except subprocess.CalledProcessError as e:
            raise Failed("the tags v%s and %s were not pushed: %s; retry the record step" % (
                self.version, go_tag, ((e.stderr or "") if isinstance(e.stderr, str) else "").strip()[-300:]),
                kind="infrastructure")
        return "evidence committed (%d items, branch %s); tagged v%s and %s at %s%s" % (
            len(manifest["items"]), self.freeze_branch, self.version, go_tag, target[:12],
            " (the records commit on the frozen %s)" % self.commit[:12] if target != self.commit else "")

    def evidence_context(self):
        """tools/release_evidence_set.py's view of this release: the core records and what the steps left."""
        import release_evidence_set as ES
        refs_text = git("show", "%s:src/core/verify_references.json" % self.commit, check=False)
        refs = None
        if refs_text:
            refs = self.rel / "record-references.json"
            refs.write_text(refs_text + "\n")
        published = sorted((self.rel / "published").rglob("published-report.json")) \
            if (self.rel / "published").is_dir() else []
        return ES.Context(
            version=self.version, commit=self.commit, tooling_commit=git("rev-parse", "HEAD"),
            date=dt.date.today().isoformat(), rel=self.rel,
            columns={c: self.rel / "reports" / ("%s.json" % c) for c in COLUMNS},
            records={c: self.rel / "records" / ("%s.record.json.gz" % c) for c in COLUMNS},
            admit=self.rel / "admit.json", ledger=self.rel / "ledger.json", references=refs,
            references_ref="%s:src/core/verify_references.json" % self.commit if refs else "",
            publish=self.args.publish or "", published=sorted(p.name for p in self.wheels()),
            wheels={p.name: p for p in self.wheels()}, steps=dict(self.state.get("steps") or {}),
            audit=self.rel / "audit.json", sums=self.rel / "SHA256SUMS", keys_bundle=self.rel / CC.KEYS_BUNDLE,
            published_check=published[-1] if published else None,
            logs=[self.rel / "logs"], box_tags=[st["tag"] for st in self.state["steps"].values() if st.get("tag")],
            # (audit w501a) where every carried part came from (its freeze, box tag, GPU, key and the sha256 of the kept
            # evidence, which is this set's core-verify/<column>.json itself): the published record stands alone
            # (the tool: one digest over the command and its package, TOOL_FILES)
            tools=dict(release_tool_sha256=tool_digest(), candidate=self.candidate_tag,
                       # the commit of the check programs, gate scripts and evidence table (the frozen commit unless
                       # a --retool moved it), and each move
                       checks_commit=self.checks, retools=list(self.state.get("retools") or []),
                       carried=dict(self.state.get("carried") or {}),
                       freeze_manifest=dict(self.state.get("freeze_manifest") or {})))
