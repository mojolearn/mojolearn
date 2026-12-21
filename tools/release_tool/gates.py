# SPDX-License-Identifier: Apache-2.0
"""gate-nvidia, gate-amd: the GPU gates (tools/release_tool/; the command is tools/release_capi.py).

  gate-nvidia   the held NVIDIA pod (tools/nvidia_central.sh up by the orchestrator), on stage-linux's gate-linux tag,
                only THE PARTS THAT ARE NOT CARRIED (carry.py, evidence.gate_plan): NVIDIA's one `identical` column, cuda
                (tools/release_core_columns.py job: tools/ops/core_verify_column.sh over the staged wheels' libraries,
                with the records an earlier box of this version put in R2, so only changed units run), then
                tools/ops/capi_gpu_gate_job.sh: the installed smoke, the linked languages on the GPU, THE FAST CHECKS
  gate-amd      the AMD droplet (tools/do_amd_steward.sh): the same for hip

Submitted, then read on a rerun. Each part has its own verdict line in the job's summary, so a green part is kept under
its key and a later freeze runs only what changed. A RED JOB KEEPS WHAT WAS GREEN IN IT (lane w506): its columns, the
smoke, the linked rows, and its fast rows per check (fast_rows.py): after a fix that touches only the red checks, the
next gate of the version runs those checks and nothing else. With every part carried on one GPU model and driver, no box
job is submitted at all. The job's inputs are pinned by sha256 and nothing of a job that ran other inputs is kept.
"""

from .base import *  # noqa: F401,F403


class Gates:
    @staticmethod
    def gate_parts(dest):
        """{part: its verdict words} of a fetched gate job: the `verdict <part>: ...` lines of its gate summary
        (tools/ops/capi_gpu_gate_job.sh; gate-SUMMARY.md under the columns' job, SUMMARY.md when the gate ran alone)."""
        found = sorted(p for p in Path(dest).rglob("*SUMMARY.md") if p.name in ("gate-SUMMARY.md", "SUMMARY.md")
                       and p.parent.name not in PART_DIRS)
        parts = {}
        for p in found:
            parts.update(dict(VERDICT_RE.findall(p.read_text(errors="replace"))))
        return parts

    def gate(self, vendor):
        step = "gate-" + vendor
        if not self.done("stage-linux"):
            raise Owed("the gates' Linux inputs are not staged yet (stage-linux)")
        st = self.state["steps"].get(step) or {}
        logs = self.rel / "logs"
        cols = [c for c, (src, _lib) in COLUMNS.items() if src == step]
        inputs = self.state.get("linux_sums_sha256")
        # (audit w501a) the Linux files on disk are still the staged ones: the keys below are computed from them and
        # the box downloads the staged bytes (a --redo build-linux after stage-linux would key one set and run another)
        # (hashed in parallel, one file a thread: asset_hashes)
        present = [self.rel / n for n in (self.state.get("linux_assets") or {}) if (self.rel / n).is_file()]
        moved = self.staged_changes({str(p.relative_to(self.rel)): h for p, h in
                                     (asset_hashes(present) if present else {}).items()})
        if moved:
            raise Failed("%s: the Linux files changed after stage-linux staged them (%s): --refreeze" % (
                step, "; ".join(moved[:4])))
        if not st.get("tag"):
            # THE CARRY (lane w501): only the parts whose inputs changed since a green freeze of this version run
            plan = self.gate_plan(vendor)
            run_cols = [c for c in cols if not plan["columns"][c][1]]
            smoke, linked, fast = not plan["smoke"][1], bool(plan["linked"]), bool(plan["fast"])
            devices = bool(plan["devices"])   # (lane w507) the device table of this GPU, owed for this commit
            carried = ["%s %s" % (c, plan["columns"][c][2]) for c in cols if c not in run_cols]
            if not smoke:
                carried.append("the installed smoke %s" % plan["smoke"][2])
            if fast and plan["fast_carry"][1]:
                why = self.restore_fast(vendor, plan["fast_carry"][1])
                if not why:
                    fast = bool(self.fast_owed(vendor))
                    if not fast:
                        carried.append("the fast table %s" % plan["fast_carry"][2])
            # (lane w506) THE DEVICE TABLE of the same library bytes, kept by an earlier gate of this version (or by
            # this freeze before a --retool): taken when no file a device check reads moved since (restore_devices)
            devices_carry = plan.get("devices_carry") or ("", None, "")
            if devices and devices_carry[1]:
                why = self.restore_devices(vendor, devices_carry[1])
                if not why:
                    devices = bool(self.devices_owed(vendor))
                    if not devices:
                        carried.append("the device table %s" % devices_carry[2])
            # (lane w505; w501a's open doubt, decided conservatively) THE GPU A CARRY CLAIMS: every carried part keeps
            # the GPU model and driver it ran on (the job's box.txt), stated in the release record (state["carried"],
            # the evidence set's tools.carried), and is carried only within this version's freezes and on the gate's
            # GPU model (carried). When no job runs at all, nothing reads the box's current driver, so the parts of one
            # gate are carried together only when they all ran on ONE model and driver; otherwise every part runs (one
            # job, one GPU, one driver for the whole gate): the release never states two drivers for one gate
            gpus = self.carried_gpus(vendor, plan, cols, run_cols, smoke, linked, fast, devices)
            if len(gpus) > 1:
                run_cols, smoke, linked, fast, devices = list(cols), True, True, True, True
                carried = ["nothing: the carried parts ran on %d GPUs or drivers (%s), so every part runs on one" % (
                    len(gpus), " | ".join(sorted(g[:60] for g in gpus)))]
            if not (run_cols or smoke or linked or fast or devices):
                for c in cols:
                    self.take_carried(c, plan["columns"][c][1], plan["columns"][c][0])
                self.state.setdefault("carried", {})["smoke:" + vendor] = {
                    k: plan["smoke"][1].get(k) for k in ("key", "commit", "tag", "gpu", "at")}
                gpu = next(iter(gpus), "")
                self.state["steps"][step] = dict(st, inputs=inputs)
                self.save()
                return "carried, no box job: %s; the linked rows, the fast table and the device table of %s are in " \
                       "the evidence table; every part ran on %s" % ("; ".join(carried), self.checks[:12], gpu or "?")
            # THE BOX JOB: the columns that run (tools/release_core_columns.py job: tools/ops/core_verify_column.sh over
            # the staged library bytes) and then the gate (tools/ops/capi_gpu_gate_job.sh, CAPI_VERIFY=quick: the full
            # verify ran once, in the columns); with every column carried, the gate job alone
            # THE FAST ROWS, PER CHECK (lane w506; fast_rows.py): when the fast part runs, the job starts
            # from the rows an earlier gate of this version kept over these very library bytes, and carries each row
            # that passed at its own unchanged key; the checks whose key moved, or that were red, run. No such rows: no
            # seed, CAPI_FAST_CARRY=0, every fast check runs. (The rows of a pre-freeze pass are never offered: they ran
            # beside other bytes.)
            seed, seed_why = FR.seed(self, vendor, step) if fast else (None, "")
            seed_word = ""
            if seed and vendor == "amd":
                seed_word = self.stage_amd_fast_seed(logs, seed)
                if not seed_word:
                    seed, seed_why = None, "every fast check runs: the kept rows could not be staged on the droplet " \
                                           "(%s)" % (logs / "gate-amd-seed.log")
            parts = dict(columns=run_cols, smoke=smoke, linked=linked, fast=fast, fast_carry=bool(seed),
                         devices=devices)
            if seed:
                parts["fast_seed"] = FR.carried_info((self.state.get("carry") or {}).get(FR.NAME % vendor) or {})
            env = self.gate_env(vendor, parts)
            if seed_word:
                env.append(seed_word)
            script = COLUMN_JOB if run_cols else GATE_JOB
            keys = {"column:" + c: plan["columns"][c][0] for c in cols}
            keys["smoke:" + vendor] = plan["smoke"][0]
            keys["fast:" + vendor] = plan["fast_carry"][0]
            keys["devices:" + vendor] = devices_carry[0]
            keys[FR.NAME % vendor] = FR.rows_key(self, vendor)
            notes = ["the fast checks: " + seed_why] if fast else []
            # THE COLUMN RECORDS IN R2 (lane w504; wired by w505): the columns that run take, beside the box's own
            # records, those an earlier box of this version put (a fresh box no longer reruns every unit), and a green
            # column puts its record for the next; the map is a 0600 file staged beside the job, removed after the submit
            with (self.records_map(run_cols, {c: self.library_sha(COLUMNS[c][1]) for c in run_cols}) if run_cols
                  else contextlib.nullcontext()) as recmap:
                tag = self.submit_gate(vendor, env, script, recmap, logs, fast_seed=seed)
            if not tag:
                raise Failed("the %s gate's R2 tag was not found under %s (%s)" % (vendor, PERSIST_HOME, logs),
                             kind="infrastructure")
            self.mark(step, "owed", "submitted", tag=tag, inputs=inputs, keys=keys, parts=parts)
            raise Owed("submitted (%s%s%s); rerun the release to read it (tools/box_persist.py fetch --tag %s)" % (
                "runs: %s" % ", ".join(run_cols + [p for p in ("smoke", "linked", "fast", "devices") if parts[p]]),
                ("; carried: " + "; ".join(carried)) if carried else "", ("; " + "; ".join(notes)) if notes else "",
                tag))
        return self.read_gate(vendor, st, cols, inputs, logs)

    def gate_env(self, vendor, parts=None):
        """THE GPU GATE JOB'S ENVIRONMENT WORDS (lane w505, w502's NEED 2: the rehearsal's dry submit uses these very
        words), for the PARTS gate() decided (dict columns, smoke, linked, fast, fast_carry); None: a gate that runs
        every part with no row carried into its fast checks. Plain words (nvidia_central.sh env_kv_ok): no URL, no map."""
        step = "gate-" + vendor
        cols = [c for c, (src, _lib) in COLUMNS.items() if src == step]
        if parts is None:
            parts = dict(columns=cols, smoke=True, linked=True, fast=True, fast_carry=False, devices=True)
        inputs = self.state.get("linux_sums_sha256") or ""
        env = ["CAPI_CANDIDATE_TAG=" + self.linux_tag, "CAPI_COLUMNS=" + ",".join(GATE_COLUMNS[vendor]),
               "CAPI_REPO=" + REPO, "CAPI_VERIFY=quick",
               # the library choice with no MOJOLEARN_LIB_NAME: the held NVIDIA pod is an L40S (sm_89), AMD an MI300X
               "CAPI_EXPECT_AUTO=" + GATE_COLUMNS[vendor][0],
               # (audit w501a) THE STAGED SUMS, pinned: the job refuses a SHA256SUMS, NATIVE-SHA256SUMS or
               # FAST-SHA256SUMS of other bytes than stage-linux staged, and names the SHA256SUMS it ran in its
               # summary (`inputs: <sha256>`), which the read below and admit compare with the staged one
               "CAPI_SUMS_SHA256=" + inputs,
               "CAPI_NATIVE_SUMS_SHA256=" + (self.staged_sha(self.native("linux") / "NATIVE-SHA256SUMS")
                                             if self.commit else ""),
               "CAPI_FAST_SUMS_SHA256=" + (self.staged_sha(self.rel / FAST_DIR / FAST_SUMS) if self.commit else "")]
        if parts.get("columns"):
            env += ["CORE_COLUMNS=" + ",".join(parts["columns"]), "CORE_THEN_GATE=1"]
        if not parts.get("smoke"):
            # (lane w501) the installed smoke of these very wheels was green in an earlier freeze of this version
            env.append("CAPI_SMOKE=carried")
        if parts.get("linked"):
            # THE LINKED LANGUAGES ON THE GPU (tools/ops/capi_gpu_gate_job.sh CAPI_INSTALL_LINKED): after the smoke,
            # tools/ops/install_checks.sh with INSTALL_EXPECT_AUTO = that library over the staged wheels and native
            # archives: go, rust, cpp and mojo must take the GPU library with no library named (rows
            # <language>-<vendor>: never the Linux build's install rows) and, on AMD, the row bound-hip measures the
            # device memory a linked program holds (the linked default's deciding measurement); read below
            env.append("CAPI_INSTALL_LINKED=1")
        if parts.get("fast"):
            # THE FAST CHECKS (capi_gpu_gate_job.sh CAPI_FAST_CHECKS): the native checks that reach code only a
            # `fast` build compiles, over the staged fast library of this commit; their table is written below
            # (the commit whose check programs and tree the job uses: THE CHECKS COMMIT, state.checks)
            env.append("CAPI_FAST_CHECKS=" + str(self.checks))
            # (lane w506) CAPI_FAST_CARRY=1 only with the kept rows of an earlier gate of this version over these very
            # library bytes staged as the job's one starting table (fast_rows.py seed); else 0: every
            # fast check runs (capi_gpu_gate_job.sh: NC_CARRY; nvidia_central.sh stages no seed)
            env.append("CAPI_FAST_CARRY=%d" % (1 if parts.get("fast_carry") else 0))
        if parts.get("devices"):
            # (lane w507) THE DEVICE COLUMN'S CHECKS (capi_gpu_gate_job.sh CAPI_DEVICE_CHECKS): every check marked gpu
            # beside the candidate's identical library of this GPU, carried by key from the frozen tree's table; the
            # device table the publish gate needs is written from it below (write_devices), in this one box job
            env.append("CAPI_DEVICE_CHECKS=" + str(self.checks))
        if self.record_all:
            env.append("CORE_RECORD_ALL=1")   # lane changed-only: every unit of the columns runs
        elif self.state.get("keys_bundle_sha256"):
            # audit changed-only: the keys bundle's sha256 as stage-linux wrote it; the gate uses a fetched bundle only
            # when it has these bytes (else every unit is recorded: never an error, never a silent reuse)
            env.append("CORE_KEYS_SHA256=" + self.state["keys_bundle_sha256"])
        return env

    def carried_gpus(self, vendor, plan, cols, run_cols, smoke, linked, fast, devices=True):
        """The distinct GPU words (model and driver, one space between words) of every part of VENDOR's gate that would
        be carried: its carried columns and smoke, its linked rows of an earlier commit, a restored fast table, a
        restored device table."""
        found = []
        found += [plan["columns"][c][1].get("gpu") for c in cols if c not in run_cols and plan["columns"][c][1]]
        if not smoke and plan["smoke"][1]:
            found.append(plan["smoke"][1].get("gpu"))
        linked_from = (self.state.get("carry") or {}).get("linked:" + vendor) or {}
        if not linked and linked_from.get("key") not in (None, self.checks):
            found.append(linked_from.get("gpu"))
        restored = (self.state.get("carried") or {}).get("fast:" + vendor)
        if not fast and restored:
            found.append(restored.get("gpu"))
        restored = (self.state.get("carried") or {}).get("devices:" + vendor)
        if not devices and restored:
            found.append(restored.get("gpu"))
        return {" ".join(str(g or "").split()) for g in found}

    # (fast_carry_ok, fast_pass_store_keys, store_key_set and store_keys_of went with lane w506: they let a gate carry
    # the rows of the pre-freeze pass when the pass's library STORE KEYS were the release build's. The pass runs beside
    # the check job's library directory, which is never the bytes a wheel ships (not stripped, not packed), so that was
    # a carry on keys alone. A gate now carries only rows that ran beside the shipped bytes: fast_rows.py)

    def stage_amd_fast_seed(self, logs, src):
        """THE KEPT FAST ROWS of an earlier gate of this version (fast_rows.py seed: the directory SRC,
        holding table/) staged on the droplet for the AMD gate's fast part, as tools/nvidia_central.sh submit stages
        them for NVIDIA (NVC_FAST_SEED). Returns the env word NC_FAST_TABLE_SEED=<dir>, or "" (said in the log) when
        the staging fails: the gate then carries no row and every fast check runs. Never a rental: the ssh target is
        the droplet that is up (do_amd_steward.sh ssh-target)."""
        src = Path(src)
        if not (src / "table" / "verdicts.tsv").is_file():
            return ""
        logs.mkdir(parents=True, exist_ok=True)
        target = subprocess.run(["bash", "tools/do_amd_steward.sh", "ssh-target"], capture_output=True, text=True,
                                cwd=str(ROOT), env=self.orch)
        words = target.stdout.split()
        if target.returncode != 0 or not words:
            (logs / "gate-amd-seed.log").write_text("no ssh target of the droplet: no seed\n")
            return ""
        dest = "/root/release-gate/%s-fast-seed" % self.commit[:12]
        tar = subprocess.Popen(["tar", "-C", str(src), "-czf", "-", "table"], stdout=subprocess.PIPE,
                               env=dict(os.environ, COPYFILE_DISABLE="1"))
        ssh = subprocess.run(["ssh", *words, "rm -rf '%s' && mkdir -p '%s' && tar -C '%s' -xzf -" % (dest, dest, dest)],
                             stdin=tar.stdout, capture_output=True, text=True)
        tar.stdout.close()
        tar.wait()
        if ssh.returncode != 0 or tar.returncode != 0:
            (logs / "gate-amd-seed.log").write_text("the seed was not staged (tar rc %s, ssh rc %s): %s\n" % (
                tar.returncode, ssh.returncode, ssh.stderr[-300:]))
            return ""
        return "NC_FAST_TABLE_SEED=%s/table" % dest

    def submit_gate(self, vendor, env, script, recmap, logs, fast_seed=None):
        """VENDOR's gate job submitted (NVIDIA: queued on the held pod; AMD: held by do_amd_steward.sh run to its end)
        with ENV and, when given, the records map file RECMAP (--records-r2). FAST_SEED (lane w506): the kept fast rows
        to stage as the job's starting table; NVIDIA's submit tool stages the directory NVC_FAST_SEED names (the AMD
        seed is staged by gate(), its word already in ENV). Returns the job's R2 tag (None when not found)."""
        records = ["--records-r2", str(recmap)] if recmap else []
        if vendor == "nvidia":
            # EXACTLY THE FROZEN COMMIT (lane w492, 2026-12-18): a clean worktree of self.commit is synced, never this
            # checkout. By this step the checkout's docs/tests/latest/ is rewritten (the evidence table is written after
            # the freeze, by design), so syncing ROOT shipped a dirty tree and the pod's jobs refused it
            # (tools/ops/tree_commit.sh sync_state_ok); the 0.9.1 gate needed it done by hand. As the AMD side
            # (`do_amd_steward.sh update <commit>`), the box gets the commit's bytes and nothing else, and no job is
            # told to accept a dirty sync (BOX_EXPECT_DIRTY_SYNC is never set here).
            tree = self.rel / "gate-nvidia-tree"
            if tree.exists():
                git("worktree", "remove", "--force", str(tree), check=False)
                shutil.rmtree(tree, ignore_errors=True)
            # (audit w492a) a registration whose directory is already gone (a run killed between add and remove) makes
            # `worktree add` refuse the path: pruned first, so the add always makes it afresh at self.commit
            git("worktree", "prune", check=False)
            # (lane w506) at THE CHECKS COMMIT (state.checks: the frozen commit unless a --retool moved it): the job's
            # scripts and check programs are that commit's; the bytes it runs are the staged ones, pinned by sha256
            git("worktree", "add", "--detach", str(tree), self.checks)
            try:
                # (a measurement build's commit may be given short: both sides as full shas)
                head = git("-C", str(tree), "rev-parse", "HEAD")
                want = git("rev-parse", self.checks + "^{commit}")
                dirty = git("-C", str(tree), "status", "--porcelain", "--untracked-files=no")
                if head != want or dirty:
                    raise Failed("the gate's clean worktree %s is at %s%s, not exactly the frozen commit %s" % (
                        tree, head[:12], " with changes" if dirty else "", want[:12]))
                run(["bash", "tools/nvidia_central.sh", "sync", GATE_LANE, tree], logs / "gate-nvidia-sync.log",
                    env=self.orch)
            finally:
                git("worktree", "remove", "--force", str(tree), check=False)
            cmd = ["bash", "tools/nvidia_central.sh", "submit", GATE_LANE, "--note", "capi gate " + self.version]
            for e in env:
                cmd += ["--env", e]
            run(cmd + records + [script], logs / "gate-nvidia-submit.log",
                env=dict(self.orch, NVC_FAST_SEED=str(fast_seed)) if fast_seed else self.orch)
            job = re.search(r"\b(nvc\d+-\d+)\b", (logs / "gate-nvidia-submit.log").read_text(errors="replace"))
            return tag_of_job(job.group(1), GATE_LANE) if job else None
        # tools/do_amd_steward.sh run holds the ssh to the end of the job (the droplet runs one job at a time)
        run(["bash", "tools/do_amd_steward.sh", "update", self.checks], logs / "gate-amd-update.log", env=self.orch)
        prefix = "capi-gate-amd-%s" % self.commit[:12]
        # (audit w501a) the tags of this prefix before the run: a run that made none (the ssh failed) must not be read
        # as an earlier job of this commit, whose parts were other
        before = {p.name for p in PERSIST_HOME.glob(prefix + "*")}
        run(["bash", "tools/do_amd_steward.sh", "run", *records, prefix, "box-out/" + prefix,
             " ".join(env) + " bash " + script], logs / "gate-amd-run.log", env=self.orch, check=False)
        tag = newest_tag(prefix)
        if tag in before:
            raise Failed("the AMD gate made no new job (its newest tag %s is an earlier one; %s)" % (
                tag, logs / "gate-amd-run.log"), kind="infrastructure")
        return tag

    def read_gate(self, vendor, st, cols, inputs, logs):
        """A submitted gate job of VENDOR read (owed until its final results are in R2): its inputs, its parts' verdicts,
        THE CARRY's green parts, the columns' evidence, the linked rows and the fast table written. FAILS on a red part
        or a job of other inputs."""
        step = "gate-" + vendor
        dest = self.rel / step
        rc = run([PY, "tools/box_persist.py", "fetch", "--tag", st["tag"], "--dest", dest, "--extract"],
                 logs / (step + "-fetch.log"), check=False)
        # (the job's own SUMMARY.md: the linked languages and the fast checks keep theirs in their own directories)
        summary = sorted(p for p in dest.rglob("SUMMARY.md") if p.parent.name not in PART_DIRS)
        if rc != 0 or not summary:
            raise Owed("no final results of %s yet" % st["tag"])
        # what the job was asked to run (a record of a job submitted before lane w501: every part)
        asked = st.get("parts") or dict(columns=cols, smoke=True, linked=True, fast=True, devices=False)
        keys = st.get("keys") or {}
        run_cols = [c for c in cols if c in asked.get("columns", cols)]
        # (audit w501a) THE INPUTS THE JOB RAN: its summary's `inputs:` line (the sha256 of the SHA256SUMS it downloaded
        # and checked every wheel against) must be the staged one this step submitted with; nothing of a job that ran
        # other inputs is kept or written
        ran_on = self.gate_inputs(dest)
        result = re.search(r"^result: (.*)$", summary[-1].read_text(), re.M)
        if ran_on != inputs or st.get("inputs") != inputs:
            raise Failed("%s: the job %s ran the Linux inputs %s, not the staged %s (submitted with %s; its result: %s)"
                         ": --redo %s" % (step, st["tag"], (ran_on or "unnamed")[:12], str(inputs)[:12],
                                          str(st.get("inputs"))[:12], result.group(1) if result else "none", step))
        gpu = self.gate_gpu(dest)
        self.carry_green_parts(vendor, dest, run_cols, asked, keys, st["tag"], gpu)
        linked = self.linked_installs(dest) if asked.get("linked") else ""
        # WHAT A RED JOB KEEPS (lane w506; the 0.9.1 NVIDIA gate of 52e3809cde was red for 1 of 31 fast checks and kept
        # nothing of its linked languages and its 30 passed checks): each part is judged by its own verdict line, so
        # the linked rows are written when THEIR part is green, and the fast part's rows are kept per check whatever
        # the job's result (fast_rows.py: the next gate of this version carries each row that passed at
        # its own unchanged key over the same library bytes, and runs the rest)
        kept = []
        linked_written = False
        if asked.get("linked") and not linked and self.gate_parts(dest).get("linked") == "green":
            self.write_linked(vendor, st["tag"], dest)
            # (audit w501a) the commit, job and GPU of these linked rows, for a later freeze's linked_carry
            self.carry_put("linked:" + vendor, self.checks, tag=st["tag"], gpu=gpu)
            linked_written = True
            kept.append("the linked rows are written")
        if asked.get("fast"):
            rows_line = FR.keep(self, vendor, dest, keys.get(FR.NAME % vendor), st["tag"], gpu)
            if rows_line:
                kept.append(rows_line)
            # the rows this job was offered (an earlier gate's): where they came from, re-hashed at admit and publish
            if asked.get("fast_seed"):
                self.state.setdefault("carried", {})[FR.NAME % vendor] = dict(asked["fast_seed"])
            else:
                self.state.setdefault("carried", {}).pop(FR.NAME % vendor, None)
            self.save()
        # (lane w507's device column, kept as every other part: lane w506) the device table of this GPU is written when
        # ITS verdict line is green, whatever another part of the job did, so a fix of that other part finds the table
        # in the evidence table and the next gate does not run the device checks again
        devices_written = False
        if asked.get("devices") and self.gate_parts(dest).get("devices") == "green":
            self.write_devices(vendor, st["tag"], dest)
            # kept under the key it was submitted with, for a later freeze or a --retool of the same library bytes
            self.keep_devices(vendor, keys.get("devices:" + vendor), st["tag"], gpu)
            self.state.setdefault("carried", {}).pop("devices:" + vendor, None)
            self.save()
            devices_written = True
            kept.append("the device table is written")
        if not result or result.group(1) != "green":
            green = ["%s column" % c for c in run_cols
                     if ((self.state.get("carry") or {}).get("column:" + c) or {}).get("tag") == st["tag"]]
            if asked.get("smoke") and ((self.state.get("carry") or {}).get("smoke:" + vendor) or {}).get("tag") == st["tag"]:
                green.append("the installed smoke")
            raise Failed("%s: %s%s%s" % (
                step, result.group(1) if result else "no result line",
                (" | the linked languages: " + linked) if linked else "",
                (" | KEPT from this job, not run again while their inputs are unchanged: %s" % "; ".join(green + kept))
                if green or kept else ""), kind=kind_of_gate(result.group(1) if result else ""))
        if linked:
            raise Failed("%s: the linked languages on the GPU: %s" % (step, linked), kind="product")
        carried = []
        for c in cols:
            if c not in run_cols:
                # carried at the submit: the same entry, still of this freeze's key, computed again now (audit w501a:
                # the submit's key was taken as given, so a key that moved since was not seen)
                key = self.column_key(c)
                if keys.get("column:" + c) and keys["column:" + c] != key:
                    raise Failed("%s: the %s column's key moved since the submit (%s, now %s): --redo %s" % (
                        step, c, keys["column:" + c][:12], key[:12], step))
                entry, why = self.carried("column:" + c, key, step)
                if not entry:
                    raise Failed("%s: the %s column was carried at the submit but is not now (%s): --redo %s" % (
                        step, c, why, step))
                self.same_gpu(step, "the %s column" % c, entry, gpu)
                self.take_carried(c, entry, key)
                carried.append("%s %s" % (c, why))
                continue
            self.state.setdefault("carried", {}).pop(c, None)   # run now: no carried evidence stands for it
            # the column's evidence document (tools/ops/core_verify_column.sh core-verify.json), whose library the
            # job checked against the candidate's columns.json (core-verify/columns.json)
            reports = sorted(dest.rglob("core-verify/%s/core-verify.json" % c))
            if not reports:
                raise Failed("%s left no core verify evidence of the %s column (%s)" % (step, c, dest))
            ran_files = sorted(dest.rglob("core-verify/columns.json"))
            if not ran_files:
                raise Failed("%s left no core-verify/columns.json (%s)" % (step, dest))
            ran = json.loads(ran_files[-1].read_text())
            lib_sha = ((ran.get("columns") or {}).get(c) or {}).get("library_sha256")
            if lib_sha != self.library_sha(COLUMNS[c][1]):
                raise Failed("%s verified %s bytes %s, not the candidate's %s" % (
                    step, COLUMNS[c][1], str(lib_sha)[:12], str(self.library_sha(COLUMNS[c][1]))[:12]))
            self.keep_report(c, reports[-1])
            self.keep_record(c, reports[-1].parent / "column.record.json.gz")
        restored = (self.state.get("carried") or {}).get("fast:" + vendor)
        if restored and not asked.get("fast"):
            self.same_gpu(step, "the fast table", restored, gpu)
        linked_from = (self.state.get("carry") or {}).get("linked:" + vendor) or {}
        if not asked.get("linked") and linked_from.get("key") not in (None, self.checks):
            self.same_gpu(step, "the linked rows", linked_from, gpu)
        if asked.get("linked") and not linked_written:
            self.write_linked(vendor, st["tag"], dest)
            # (audit w501a) the commit, job and GPU of these linked rows, for a later freeze's linked_carry
            self.carry_put("linked:" + vendor, self.checks, tag=st["tag"], gpu=gpu)
        if asked.get("fast"):
            self.write_fast(vendor, st["tag"], dest)
            # (audit w501a) the green fast table kept under the key it was submitted with, for a later freeze
            if keys.get("fast:" + vendor):
                self.keep_fast(vendor, keys["fast:" + vendor], st["tag"], gpu)
            self.state.setdefault("carried", {}).pop("fast:" + vendor, None)
        if asked.get("devices") and not devices_written:
            # (lane w507) the device table of this GPU at the frozen commit, from the job's device-checks/ (no other
            # job, no second rental, no `nvidia_central.sh evidence` by hand)
            self.write_devices(vendor, st["tag"], dest)
            self.keep_devices(vendor, keys.get("devices:" + vendor), st["tag"], gpu)
            self.state.setdefault("carried", {}).pop("devices:" + vendor, None)
        restored = (self.state.get("carried") or {}).get("devices:" + vendor)
        if restored and not asked.get("devices"):
            self.same_gpu(step, "the device table", restored, gpu)
        if not asked.get("smoke"):
            key = self.smoke_key(vendor)
            entry, why = self.carried("smoke:" + vendor, key, step)
            if not entry or (keys.get("smoke:" + vendor) and keys["smoke:" + vendor] != key):
                raise Failed("%s: the installed smoke was carried at the submit but is not now (%s): --redo %s" % (
                    step, why if not entry else "its key moved since the submit", step))
            self.same_gpu(step, "the installed smoke", entry, gpu)
            self.state.setdefault("carried", {})["smoke:" + vendor] = {
                k: entry.get(k) for k in ("key", "commit", "tag", "gpu", "at")}
            carried.append("the installed smoke %s" % why)
        else:
            self.state.setdefault("carried", {}).pop("smoke:" + vendor, None)
        self.save()
        return "green (%s)%s" % (st["tag"], ("; carried: " + "; ".join(carried)) if carried else "")

    @staticmethod
    def _gate_files(dest, names):
        """The files NAMES of a fetched gate job that are the job's own (not the linked languages', the fast checks' or
        the device column's checks')."""
        return sorted(p for p in Path(dest).rglob("*") if p.name in names and p.is_file()
                      and p.parent.name not in PART_DIRS)

    @classmethod
    def gate_inputs(cls, dest):
        """The sha256 of the SHA256SUMS a fetched gate job downloaded (its summary's `inputs:` line), "" when it names
        none (tools/ops/capi_gpu_gate_job.sh, audit w501a)."""
        for p in cls._gate_files(dest, ("gate-SUMMARY.md", "SUMMARY.md")):
            found = re.search(r"^inputs: ([0-9a-f]{64})\s*$", p.read_text(errors="replace"), re.M)
            if found:
                return found.group(1)
        return ""

    @classmethod
    def gate_gpu(cls, dest):
        """The GPU a fetched gate job ran on: its box.txt (model and driver as nvidia-smi or rocm-smi state them),
        without the host line, one space between words; "" when there is none."""
        for p in cls._gate_files(dest, ("box.txt",)):
            text = " ".join(ln.strip() for ln in p.read_text(errors="replace").splitlines()
                            if ln.strip() and not ln.startswith("host "))
            if text:
                return " ".join(text.split())[:400]
        return ""

    @staticmethod
    def same_gpu(step, what, entry, gpu):
        """(audit w501a) A part carried into a job that ran on this freeze's box: the box's GPU (model and driver) must
        be the one the carried part ran on, else the carried part is not this box's evidence and FAILS (--redo)."""
        if gpu and " ".join((entry.get("gpu") or "").split()) != gpu:
            raise Failed("%s: %s was carried from a run on %s, but this freeze's job ran on %s: --redo %s" % (
                step, what, (entry.get("gpu") or "an unrecorded GPU")[:80], gpu[:80], step))

    def carry_green_parts(self, vendor, dest, run_cols, asked, keys, tag, gpu):
        """THE GREEN PARTS of a fetched gate job, each put in THE CARRY under the key it was submitted with, also when
        another part of the job is red (a fix then reruns only that part): a column whose own run exited 0 over the
        staged library bytes with no owed lane, and the installed smoke when its verdict line is green; each with the
        GPU it ran on (GPU). A part that ran red drops a green entry of the same key (carry_drop). (The job's inputs
        were checked to be the staged ones before this.)"""
        ran_files = sorted(Path(dest).rglob("core-verify/columns.json"))
        ran = json.loads(ran_files[-1].read_text()) if ran_files else {}
        for c in run_cols:
            rec = (ran.get("columns") or {}).get(c) or {}
            reports = sorted(Path(dest).rglob("core-verify/%s/core-verify.json" % c))
            try:
                owed = CC.held_lanes(json.loads(reports[-1].read_text())) if reports else ["no report"]
            except (OSError, ValueError):
                owed = ["unreadable report"]
            if rec.get("rc") == 0 and reports and not owed \
                    and rec.get("library_sha256") == self.library_sha(COLUMNS[c][1]):
                self.carry_put("column:" + c, keys.get("column:" + c), report=reports[-1],
                               record=reports[-1].parent / "column.record.json.gz", tag=tag, gpu=gpu)
            elif "rc" in rec:
                self.carry_drop("column:" + c, keys.get("column:" + c))
        if asked.get("smoke"):
            verdict = self.gate_parts(dest).get("smoke") or ""
            if verdict == "green":
                self.carry_put("smoke:" + vendor, keys.get("smoke:" + vendor), tag=tag, gpu=gpu)
            elif verdict.startswith("red"):
                self.carry_drop("smoke:" + vendor, keys.get("smoke:" + vendor))

    def step_gate_nvidia(self):
        return self.gate("nvidia")

    def step_gate_amd(self):
        return self.gate("amd")
