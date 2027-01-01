# SPDX-License-Identifier: Apache-2.0
"""The steps that run on this Mac: build-macos, audit, smoke-macos (tools/release_tool/; the command is
tools/release_capi.py). No Apple machine is ever rented (AGENTS.md hard rule): these refuse to run off macOS.

  build-macos   THE APPLE BUILD (tools/ops/apple_release_build.sh <commit> <rel>/apple), started IN THE BACKGROUND right
                after build-linux is submitted and read on a rerun (its status file; its lock's process). It builds in
                its own worktree with its own unit store: units and fronts are taken by key across commits, only the
                changed ones compile, at one compiler worker; it verifies nothing in a release (APPLE_RELEASE_CHECK=0).
                Then the Apple wheel is packed (tools/ops/capi_wheel.py pack --platform macos) and its native archive
                made. --macos-libs DIR takes libraries built elsewhere on this Mac
  audit         tools/ops/capi_wheel.py audit over every wheel of both platforms; then THE VERIFY SMOKE GATE: the one
                verify-smoke.yml run build-linux dispatched must have concluded success. A run GitHub failed for its
                own reasons is dispatched again by `--retry audit` (same wheel, same commit)
  smoke-macos   THE APPLE COLUMN, the one Metal verification of a freeze: tools/ops/core_verify_column.sh --target metal
                over the unpacked macOS wheel (the bytes that ship), with the pack's shipped keys beside the libraries
                and this Mac's prior records, so only changed units run; carried whole when the shipped Metal library
                set is an earlier freeze's (carry.column_key). Then the macOS wheel installed and smoked (carried by its
                key), then THE BREW ROW (tools/ops/install_checks.sh brew), written at every freeze
"""

from .base import *  # noqa: F401,F403

import macos_floor  # noqa: E402  (tools/ops, on the path since .base)

#: The macOS floor the Apple wheel is packed at (lane w508): the Metal libraries' minimum, which is the Mojo runtime's
#: own floor (stated once: tools/ops/macos_floor.py METAL_MINIMUM_MACOS). The pack refuses a library or a Metal payload
#: whose minimum is above it, so a Metal 4 build (macOS 26 payloads) never reaches a release.
MACOS_FLOOR = macos_floor.METAL_MINIMUM_MACOS

class BuildMacos:
    def apple_libs(self):
        """THE APPLE LIBRARIES of the frozen commit from tools/ops/apple_release_build.sh (lane w504; wired by w505),
        started IN THE BACKGROUND on this Mac (its own session: the release run goes on to the next steps and a rerun
        reads it) and read from <rel>/apple/status on a later run: `done <commit12> ...` gives the directory its
        macos-libs.txt names; `FAILED ...` FAILS with that line; anything else is OWED while the tool's lock names a live
        process, and FAILS ("stopped without a status") when it does not. The tool builds in ITS OWN worktree
        ($APPLE_RELEASE_TREE, default ~/mojolearn-wt/apple-release: it holds the pixi environment the build compiles
        with, and is moved with a forced checkout), never in THE FROZEN TREE, whose evidence table a forced checkout
        would wipe; the frozen tree compiles nothing but the Mojo API's package. Its unit store is $APPLE_UNIT_STORE
        (default ~/mojolearn-evidence/unit-store-apple: units copied across commits, never pruned). Never an Apple
        machine: the tool refuses to run off macOS, and so does this step. --redo build-macos starts it again."""
        out = self.rel / "apple"
        st = self.state["steps"].get("build-macos") or {}
        status_file = out / "status"
        status = status_file.read_text(errors="replace").strip() if status_file.is_file() else ""
        if st.get("apple_commit") == self.commit:
            if status.startswith("done %s" % self.commit[:12]):
                listed = out / "macos-libs.txt"
                libs = listed.read_text().strip() if listed.is_file() else ""
                if not libs or not Path(libs).is_dir():
                    raise Failed("the Apple build says %r but names no library directory (%s)" % (status[:120], listed))
                return libs
            if status.startswith("FAILED"):
                raise Failed("the Apple build (%s) of %s: %s (%s; --redo build-macos starts it again)" % (
                    APPLE_BUILD, self.commit[:12], status[:300], out / "apple-build.log"), kind="compilation")
            # (audit w505a) the tool refused to start because another Apple build held its lock (it exits 3 before it
            # writes any status): that build is not this one, so this one never runs; said, never read as running
            told = (out / "apple-build.log").read_text(errors="replace") if (out / "apple-build.log").is_file() else ""
            held = re.search(r"another Apple build \(pid (\d+)\) holds", told)
            if not status and held:
                raise Failed("the Apple build of %s did not start: another Apple build (pid %s) held the lock; when it "
                             "has ended, --redo build-macos (%s)" % (self.commit[:12], held.group(1),
                                                                     out / "apple-build.log"), kind="infrastructure")
            lock = Path(os.environ.get("APPLE_RELEASE_LOCK",
                                       str(Path.home() / "mojolearn-evidence" / "apple-release-build.lock")))
            try:
                pid = int((lock / "pid").read_text().strip())
                os.kill(pid, 0)
                alive = True
            except (OSError, ValueError):
                alive = False
            if alive:
                raise Owed("the Apple build of %s is running (pid %d): %s" % (self.commit[:12], pid,
                                                                               status[:200] or "starting"))
            raise Failed("the Apple build of %s stopped without a status (%s; its log %s; --redo build-macos)" % (
                self.commit[:12], status[:200] or "none", out / "apple-build.log"), kind="infrastructure")
        if sys.platform != "darwin":
            raise Owed("the Apple libraries are built on the Mac (tools/ops/apple_release_build.sh): run the release "
                       "there, or pass --macos-libs DIR of %s" % self.commit[:12])
        out.mkdir(parents=True, exist_ok=True)
        # (a status of an earlier start is never read as this one's)
        status_file.unlink(missing_ok=True)
        # (audit w505a) APPLE_RELEASE_CHECK=0: the tool's own Mac GPU check is left out in a release; THE ONE METAL
        # VERIFY of a freeze is smoke-macos's (metal_column) over the bytes the macOS wheel ships, which the tool's check
        # of the unstripped bytes could never stand for (the pack strips and re-signs them)
        with open(out / "apple-build.log", "w") as log:
            subprocess.Popen(["bash", APPLE_BUILD, self.commit, str(out)], cwd=str(ROOT), stdout=log,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                             env=dict(os.environ, APPLE_RELEASE_CHECK="0"))
        self.state["steps"]["build-macos"] = dict(st, apple_commit=self.commit)
        self.save()
        raise Owed("the Apple build of %s started in the background (%s; its log %s): rerun the release to read it" % (
            self.commit[:12], APPLE_BUILD, out / "apple-build.log"))

    def step_build_macos(self):
        # --macos-libs DIR (the Apple libraries of the frozen commit, built elsewhere on this Mac) is taken as given;
        # otherwise the Apple build tool is started in the background and read (apple_libs)
        libs = self.args.macos_libs or self.apple_libs()
        out = self.dist("macos")
        if out.exists():
            shutil.rmtree(out)
        # the Apple libraries of the frozen commit: smoke-macos runs the Apple column over these exact files
        libs = str(Path(libs).resolve())   # (absolute: the scripts below run in THE FROZEN TREE, lane w501)
        self.state["macos_libs"] = libs
        self.save()
        runtime = ROOT / ".pixi" / "envs" / "default" / "lib"
        # THE WHEEL'S FLOOR IS THE MOJO RUNTIME'S, macOS 15 (lane w508): every library and Metal payload must run there
        # (capi_build.sh builds the Metal libraries for apple-m1, whose AIR is macOS 15); one above it refuses the pack
        # the native command line (tools/ops/cli_program.py), made in the package step into a directory of its own: the
        # libraries' directory stays the files the Apple column verifies
        cli = self.rel / "command-line" / "macos"
        run([PY, "tools/ops/cli_program.py", "build", "--out", cli, *self.mojo_compiler()],
            self.rel / "logs" / "command-line-macos.log", cwd=self.repo)
        run([PY, "tools/ops/capi_wheel.py", "pack", "--platform", "macos", "--libs", libs, "--out", out,
             "--part", "command-line=%s" % (cli / "mojolearn"),
             "--runtime-dir", runtime, "--version", self.version, "--macos-floor", MACOS_FLOOR]
            + (["--modes", self.args.modes] if self.args.modes else []),
            self.rel / "logs" / "pack-macos.log", cwd=self.repo)
        # THE WHEEL SIZES (tools/ops/wheel_sizes.py: a listing of the packed wheel, seconds), compared with the last macOS
        # table of any release here; a report: no limit is given, and a listing that fails fails nothing (check=False)
        last = max(self.dir.parent.glob("*/*/wheel-sizes/macos/wheel_sizes.tsv"), key=lambda p: p.stat().st_mtime, default=None)
        sizes_log = self.rel / "logs" / "wheel-sizes-macos.log"
        run([PY, "tools/ops/wheel_sizes.py", *sorted(out.glob("*.whl")), "--out", self.rel / "wheel-sizes" / "macos"]
            + (["--previous", last.parent] if last else []), sizes_log, check=False, cwd=self.repo)
        print(sizes_log.read_text(errors="replace"), end="")
        # THE macOS NATIVE ARCHIVE (docs/release/HOMEBREW.md): the wheel just packed, repackaged (its library files byte
        # for byte, the frozen commit's headers), as the Linux build job does for its wheels
        # (archive itself refuses wheels that do not match out/SHA256SUMS and a set with no core archive)
        native = self.native("macos")
        if native.exists():
            shutil.rmtree(native)
        # the Mojo API's package (native_archive.py mojo: src/mojo_api precompiled by this checkout's pinned toolchain,
        # through pixi), carried by the core archive at lib/mojo/, as the Linux build job does
        mojo = self.rel / "mojo-package" / "macos"
        if mojo.exists():
            shutil.rmtree(mojo)
        run([PY, "tools/ops/native_archive.py", "mojo", "--out", mojo, *self.mojo_compiler()],
            self.rel / "logs" / "mojo-package-macos.log", cwd=self.repo)
        run([PY, "tools/ops/native_archive.py", "archive", "--wheels", out, "--out", native,
             "--mojo-package", mojo / "mojo_api.mojoc"], self.rel / "logs" / "native-macos.log", cwd=self.repo)
        return "%s; macOS native archive in %s" % (", ".join(p.name for p in out.glob("*.whl")), native)

    def step_audit(self):
        wheels = self.wheels()
        platforms = {p.parent.name for p in wheels}
        if platforms != {"linux", "macos"}:
            raise Owed("the wheels of %s are not built yet" % ", ".join(sorted({"linux", "macos"} - platforms)))
        run([PY, "tools/ops/capi_wheel.py", "audit", *wheels, "--version", self.version,
             # (both platforms' package steps make the native command line: a release's wheels must hold it)
             "--require", "command-line", "--json", self.rel / "audit.json"], self.rel / "logs" / "audit.log", cwd=self.repo)
        return "%d wheels audited; %s" % (len(wheels), self.verify_smoke_gate())

    def smoke_token(self):
        """build-linux's verify-smoke run-name token: its record's `verify_smoke` (KEPT), else the token its done line
        states (a record written before the key was kept)."""
        st = self.state["steps"].get("build-linux") or {}
        if st.get("verify_smoke"):
            return st["verify_smoke"]
        found = re.search(r"run-name token ([0-9a-f]{12})\b", st.get("line") or "")
        return found.group(1) if found else ""

    def verify_smoke_gate(self):
        """THE VERIFY SMOKE STOPS THE RELEASE (lane w483; before, build-linux dispatched verify-smoke.yml and it only
        reported, and a red run was passed over): the ONE run build-linux dispatched for the frozen commit, found by
        its run-name token (tools/ops/verify_smoke_dispatch.py smoke_verdict), must have concluded success. Owed while it
        runs; failed, naming the run's failed steps and the smoke's own, when it is red or missing. A red smoke of the
        product is fixed by a new freeze. (lane w506) A run that GitHub failed for its own reasons is an infrastructure
        failure: `--retry audit` dispatches the same wheel of the same commit again, once per run of the tool, and
        nothing is re-frozen."""
        import verify_smoke_dispatch as VS   # tools/ops is on sys.path (module top)
        st = self.state["steps"].get("build-linux") or {}
        if "audit" in self.retry_steps and st.get("verify_smoke") and not getattr(self, "_smoke_retried", False):
            self._smoke_retried = True
            st = dict(st)
            st.pop("verify_smoke")
            said = self.dispatch_release_workflows(st)
            raise Owed("the verify smoke is dispatched again (--retry audit): %s" % said)
        token = self.smoke_token()
        if not token:
            raise Owed("build-linux has not dispatched the verify smoke of %s yet" % self.commit[:12])
        try:
            state, line = VS.smoke_verdict(self.version, self.commit, token, REPO)
        except SystemExit as e:
            raise Owed("the verify smoke run (token %s) could not be read: %s" % (token, e))
        if state == "green":
            return "the verify smoke is green: " + line
        if state == "running":
            raise Owed("the verify smoke has not concluded: " + line)
        raise Failed("the verify smoke of %s %s is %s: %s" % (self.version, self.commit[:12], state, line))

    def step_smoke_macos(self):
        if sys.platform != "darwin":
            raise Owed("smoke-macos runs on the Mac")
        out = self.rel / "smoke-macos"
        libs = self.args.macos_libs or self.state.get("macos_libs")
        if not libs:
            raise Owed("the Apple libraries build-macos packed (--macos-libs) are not known")
        lib = Path(libs) / ("lib%s.dylib" % CC.library("metal"))
        if not lib.is_file():
            raise Failed("%s is missing" % lib)
        # the column verifies the bytes the macOS wheel SHIPS (2026-12-18: the pack strips and re-signs each Apple
        # library, capi_wheel.py `strip -x` + codesign, so the shipped bytes are not --macos-libs' and comparing the two
        # sha256 failed every release): the macOS wheel's mojolearn/lib is unpacked as a column runs it, each library
        # checked against columns.json by the unpack (tools/release_core_columns.py unpack, as the Linux gates do), and
        # the column runs over THAT directory. The keys beside --macos-libs are bound to the unstripped bytes; the keys
        # the pack wrote for the shipped bytes (dist/macos/unit-keys) are placed beside them (metal_column, lane w506),
        # so a unit unchanged against a prior column over shipped bytes is taken and only the changed units run.
        # THE CARRY (lane w501): the Apple column of an earlier freeze of this version whose Metal library set (the
        # shipped bytes of the macOS wheel) and verify harness are this freeze's is taken with its evidence document
        key = self.column_key("metal")
        entry, why = self.carried("column:metal", key, "smoke-macos")
        if entry:
            self.take_carried("metal", entry, key)
            column_line = "Apple column %s" % why
        else:
            column = self.metal_column(out, lib, key)
            column_line = "Apple column verified (%s; %s)" % (column, why)
        # the installed wheel: imports, the library choice, a quick verify (the full one is the column above, once);
        # carried when the macOS wheel is byte-equal to a smoked one of this version (macos_smoke_key)
        smoke_key = self.macos_smoke_key()
        entry, why = self.carried("smoke:macos", smoke_key, "smoke-macos")
        if entry:
            self.state.setdefault("carried", {})["smoke:macos"] = {k: entry.get(k) for k in ("key", "commit", "at")}
            self.save()
            smoke_line = "macOS wheel's smoke %s" % why
        else:
            modes = (self.args.modes or "identical,fast").split(",")
            cmd = [PY, "tools/ops/capi_wheel.py", "smoke", "--wheels", self.dist("macos"), "--out", out,
                   "--column", "mojolearn_core", "--column", "mojolearn_core_metal_identical",
                   "--verify-must-pass", "--expect-auto", "mojolearn_core_metal_identical"]
            if "fast" in modes:
                cmd += ["--import-column", "mojolearn_core_metal_fast"]
            try:
                run(cmd, self.rel / "logs" / "smoke-macos.log", cwd=self.repo)
            except Failed:
                self.carry_drop("smoke:macos", smoke_key)
                raise
            self.state.setdefault("carried", {}).pop("smoke:macos", None)
            self.carry_put("smoke:macos", smoke_key)
            smoke_line = "macOS wheel installed and smoked (%s; %s)" % (out, why)
        return "%s; %s; %s; %s" % (column_line, smoke_line, self.metal_devices(out), self.release_brew())

    def metal_table_written(self):
        """(lane w507) The Metal device table of exactly the frozen commit is in the evidence table, every row passed."""
        dest = self.repo / LATEST_DIR
        if not (dest / VT.column_table("metal")).is_file():
            return False
        head, rows = VT.read_table(dest, VT.column_table("metal"))
        return head.get("format") == VT.FORMAT and head.get("sha") == self.checks and bool(rows) \
            and all(r.get("verdict") == "passed" for r in rows.values())

    def metal_devices(self, out):
        """THE METAL DEVICE COLUMN'S CHECKS on this Mac, beside smoke-macos (lane w507): every native check marked gpu
        (tools/ops/native_checks_gpu_job.sh, NC_LIB_TARGET=metal), each row carried by its key from the frozen tree's
        table, beside the macOS wheel's own identical Metal library and CPU library (unpacked as the column runs them;
        MOJOLEARN_LIB_DIR, NC_TS_LIB_COMMIT, NC_LINK_BUILD_LIB=0: nothing of the library is built), in the frozen tree
        (NC_TREE), the release checks' files fetched into this Mac's models directory first (tools/dataset_store.sh
        release-keys, each pulled and checked against its pin, side by side), under the Metal lock (tools/mac_slot.py)
        with one compile at a time (the laptop's rule: NC_TS_JOBS=1, MOJOLEARN_COMPILE_JOBS=1). Its table is written at
        the frozen commit (write_devices). Skipped, with words, when that table is already there."""
        if self.metal_table_written():
            return "the Metal device table of %s is in the evidence table" % self.checks[:12]
        # APPLE'S COLUMN IS GATED BY THE CORE VERIFY (Andrew, 2026-12-19: "ship on verify"; verdict_table.py THE PUBLISH
        # GATE'S DEVICE PART): the publish gate asks no Metal device table unless this tool wrote one for this commit.
        # `--metal-devices` runs the release checks on this Mac's GPU and writes it; then the gate reads it too.
        if not getattr(self.args, "metal_devices", False):
            return "the Apple column is gated by the core verify (no Metal device table is asked; --metal-devices " \
                   "runs the release checks on this Mac)"
        # (lane w506) THE DEVICE TABLE CARRIED (evidence.restore_devices): the table this Mac wrote beside the same
        # library bytes, in an earlier freeze of this version or before a --retool, taken when no file a device check
        # reads moved since
        key = self.devices_key("macos")
        entry, why = self.carried("devices:macos", key, "smoke-macos")
        if entry and not self.restore_devices("macos", entry) and self.metal_table_written():
            return "the Metal device table %s" % why
        logs = self.rel / "logs"
        lib = out / "device-lib"
        if lib.exists():
            shutil.rmtree(lib)
        run([PY, "tools/release_core_columns.py", "unpack", "--wheels", self.dist("macos"), "--out", lib],
            logs / "smoke-macos-device-unpack.log", cwd=self.repo)
        for name in ("lib%s.dylib" % CC.library("metal"), "libmojolearn_core.dylib"):
            if not (lib / name).is_file():
                raise Failed("the macOS wheel holds no %s for the Metal device checks (%s)" % (
                    name, logs / "smoke-macos-device-unpack.log"))
        keys = subprocess.run(["sh", "tools/dataset_store.sh", "release-keys"], capture_output=True, text=True,
                              cwd=str(self.repo))
        if keys.returncode != 0:
            raise Failed("the release checks' files could not be listed (tools/dataset_store.sh release-keys): %s" % (
                (keys.stderr or keys.stdout).strip()[-300:]))
        wanted = [k for k in keys.stdout.split() if k]

        def pull(key):
            # verify first: a file already here at its pin is not fetched again (each is checked by its SHA-256)
            if subprocess.run(["sh", "tools/dataset_store.sh", "verify", key], capture_output=True,
                              cwd=str(self.repo)).returncode == 0:
                return ""
            p = subprocess.run(["sh", "tools/dataset_store.sh", "pull", key], capture_output=True, text=True,
                               cwd=str(self.repo))
            return "" if p.returncode == 0 else "%s: %s" % (key, (p.stderr or p.stdout).strip()[-200:])
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(8, len(wanted)))) as pool:
            failed = [w for w in pool.map(pull, wanted) if w]
        if failed:
            raise Failed("the release checks' files did not fetch to this Mac: %s" % "; ".join(failed[:4]),
                         kind="infrastructure")
        res = out / DEVICE_DIR
        if res.exists():
            shutil.rmtree(res)
        env = dict(os.environ, NC_FILTER="release_*", NC_MODE="identical", NC_LIB_TARGET="metal", NC_TREE=str(self.repo),
                   NC_EXPECT_COMMIT=str(self.checks), NC_TS_LIB_COMMIT=str(self.checks), NC_LINK_BUILD_LIB="0",
                   MOJOLEARN_LIB_DIR=str(lib), NC_TABLE_HOME=str(out / "device-tables"),
                   NC_BIN_DIR=str(out / "device-bin"), MOJOLEARN_RESULTS_DIR=str(res), NC_TS_JOBS="1",
                   MOJOLEARN_COMPILE_JOBS="1")
        rc = run([PY, "tools/mac_slot.py", "--wait-timeout", "3600", "metal", "--",
                  "bash", "tools/ops/native_checks_gpu_job.sh"], logs / "device-checks-metal.log", env=env,
                 check=False, cwd=self.repo)
        if rc != 0:
            raise Failed("the Metal device column's checks exited %d: %s" % (rc, res / "SUMMARY.md"))
        self.write_devices(None, "smoke-macos", out)
        self.state.setdefault("carried", {}).pop("devices:macos", None)
        self.keep_devices("macos", key, "smoke-macos", "")
        return "the Metal device column's checks written (%s)" % VT.column_table("metal")

    def metal_column(self, out, lib, key):
        """THE APPLE COLUMN run over the bytes the macOS wheel ships; kept (keep_report, keep_record) and, green, put in
        THE CARRY under the column's KEY (computed before it ran); red or with an owed lane, a green of that key is
        dropped. Returns the column's directory; FAILS when the column is red."""
        shipped_lib = out / "shipped-lib"
        if shipped_lib.exists():
            shutil.rmtree(shipped_lib)
        # THE SHIPPED KEYS beside the shipped bytes (lane w506): the pack wrote each library's keys again for the bytes it
        # ships (tools/ops/capi_wheel.py write_shipped_keys: dist/macos/unit-keys/, only when the chain from the built
        # bytes holds); placed beside the unpacked libraries, as a Linux gate places the keys bundle, they let
        # tools/release_changed.py bind them to these bytes. With no keys file for a library nothing is taken for it
        shipped_keys = self.dist("macos") / "unit-keys"
        run([PY, "tools/release_core_columns.py", "unpack", "--wheels", self.dist("macos"), "--out", shipped_lib]
            + (["--keys-from", shipped_keys] if shipped_keys.is_dir() else []),
            self.rel / "logs" / "smoke-macos-unpack.log", cwd=self.repo)
        shipped = self.library_sha(CC.library("metal"))
        got = shipped_lib / lib.name
        if not got.is_file() or (shipped and sha256(got) != shipped):
            raise Failed("%s is not the Metal library the macOS wheel's columns.json names (%s)" % (
                got, (shipped or "no entry")[:12]))
        # THE CPU LIBRARY BESIDE IT (2026-12-20): the Metal library serves a device='cpu' lane by loading
        # libmojolearn_core.dylib from its own directory, and the column has such lanes (19 were refused by a check
        # that ran before the CPU library was built). Here both come out of the one macOS wheel, so the order is the
        # wheel's; this line says so before an hour of verify, not after
        if not (shipped_lib / "libmojolearn_core.dylib").is_file():
            raise Failed("%s holds no libmojolearn_core.dylib: the Metal library loads the CPU library from its own "
                         "directory for every device='cpu' lane (%s)" % (
                             shipped_lib, self.rel / "logs" / "smoke-macos-unpack.log"))
        libs = str(shipped_lib)
        # THE APPLE COLUMN: the core verify of every lane, its tamper test and the per-lane budget, under the Metal
        # lock (one Metal job on this Mac at a time; the core verify spreads its lanes over the cores itself)
        column = out / "core-verify-metal"
        # CHANGED ONLY (lane changed-only, 2026-12-10): the priors are this Mac's records of the Apple column and the
        # last recorded release's (tools/release_changed.py: a unit is taken only when the keys beside --macos-libs are
        # bound to these bytes and its bytes and key are a passed prior's); --record-all passes none
        # (lane w506) ONE APPLE VERIFICATION, OF THE CHANGED UNITS: this is the only Metal verify of a freeze (the Apple
        # build tool runs none in a release: APPLE_RELEASE_CHECK=0, audit w505a), it runs over the shipped bytes, and a
        # unit is taken from a prior record of this Mac (a column an earlier freeze ran over shipped bytes) only by that
        # one decision: the same unit bytes, reach and runtime, under the same harness. A prior that ran over other
        # bytes (the build tool's check of unstripped libraries, by hand) matches no shipped byte and gives nothing
        reuse = []
        if not self.record_all:
            import column_records as RECORDS   # tools/ is on sys.path (module top)
            try:
                reuse = [a for p in RECORDS.priors("metal") for a in ("--reuse-unchanged", str(p))]
            except (OSError, ValueError, SystemExit, KeyError) as e:
                print("no prior records of the Apple column (%s): every unit runs" % str(e)[:200])
        rc = run([PY, "tools/mac_slot.py", "--wait-timeout", "3600", "metal", "--",
                  "bash", CC.COLUMN_TOOL, "--target", "metal", "--mode", "identical", "--lib-dir", libs, *reuse, column],
                 self.rel / "logs" / "core-verify-metal.log", env=dict(os.environ, PYTHON=PY), check=False,
                 cwd=self.repo)
        if rc != 0:
            self.carry_drop("column:metal", key)
            raise Failed("the Apple column (tools/ops/core_verify_column.sh --target metal) exited %d: %s" % (
                rc, column / "SUMMARY.txt"), kind="product")
        CHANGED.store(column, "metal")   # this Mac's record of the column, for its next run
        self.keep_report("metal", column / "core-verify.json")
        self.keep_record("metal", column / "column.record.json.gz")
        self.state.setdefault("carried", {}).pop("metal", None)   # run now: no carried evidence stands for it
        # (an OWED lane is no green column: the admission holds it; never carried). The key is the one computed before
        # the run: the inputs it ran over
        if not CC.held_lanes(json.loads((column / "core-verify.json").read_text())):
            self.carry_put("column:metal", key, report=column / "core-verify.json",
                           record=column / "column.record.json.gz")
        else:
            self.carry_drop("column:metal", key)
        self.save()
        return column

    def macos_artifacts(self):
        """The sha256 of the release's dist/macos/SHA256SUMS (the macOS wheel build-macos packed), "" before it exists:
        the artifacts the brew row must be of (verdict_table.install_gate, THE BREW ROW)."""
        sums = self.dist("macos") / "SHA256SUMS"
        return sha256(sums) if sums.is_file() else ""

    def release_brew(self):
        """THE BREW ROW of the release (docs/release/HOMEBREW.md; tools/ops/verdict_table.py write_brew), on this Mac,
        once: tools/ops/install_checks.sh brew over the macOS wheel build-macos packed (dist/macos) and its native
        archive (native/macos): the Homebrew formula generated for that archive, tapped from a local directory,
        `brew install` and `brew test` (the formula's own C program against the installed header and library). The
        Linux build states brew "not on this machine"; its row is this one. Written at the frozen commit, of these
        wheels; a red brew FAILS the step with its SUMMARY line."""
        want = self.macos_artifacts()
        native = self.native("macos")
        if not want or not (native / "NATIVE-SHA256SUMS").is_file():
            raise Failed("the brew install check needs the macOS wheel and its native archive (build-macos): %s, %s"
                         % (self.dist("macos") / "SHA256SUMS", native / "NATIVE-SHA256SUMS"))
        if self.repo_git("rev-parse", "HEAD") != self.checks:
            raise Failed("the checkout %s is at %s, not the frozen %s: the brew row is written at the frozen commit" % (
                self.repo, self.repo_git("rev-parse", "HEAD")[:12], self.checks[:12]))
        # (lane w506: "freeze the shipped bytes, not a commit") THE BREW ROW CARRIED: a passed row of these very macOS
        # wheels, at the key its files give now, executed at an earlier commit of this release with nothing it ran over
        # moved since (verdict_table.install_gate, install_carry), is this commit's: brew is not run again
        if "smoke-macos" not in self.redo_steps and not self.record_all and not VT.install_gate(
                self.repo, self.checks, self.linux_artifacts() or want, brew=want, languages=False):
            return "the brew row of these macOS wheels is in the evidence table (%s/%s)" % (LATEST_DIR, VT.INSTALL_TABLE)
        run_dir = self.rel / "brew-check"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        rc = run(["bash", "tools/ops/install_checks.sh", "brew"], self.rel / "logs" / "brew-check.log",
                 env=dict(os.environ, MOJOLEARN_RESULTS_DIR=str(run_dir), INSTALL_DIST=str(self.dist("macos")),
                          INSTALL_NATIVE=str(native), INSTALL_PYTHON=PY,
                          AT_TOOLCHAINS=str(self.rel / "toolchains")), check=False, cwd=self.repo)
        summary = run_dir / "SUMMARY.md"
        lines = summary.read_text(errors="replace").splitlines() if summary.is_file() else []
        if rc != 0:
            # THE MAC'S OWN TOOLS (lane w492, 2026-12-18): on a Mac whose /Library/Developer/CommandLineTools is older
            # than macOS, Homebrew refuses every install it builds ("Your Command Line Tools (CLT) does not support
            # macOS 26": the 0.9.1 brew-check/logs/brew.log). That is this Mac, not the formula or the archive: the
            # failure says so and how to fix it, in one line. The check is neither skipped nor softened.
            brew_log = run_dir / "logs" / "brew.log"
            brew_text = brew_log.read_text(errors="replace") if brew_log.is_file() else ""
            clt = re.search(r"Your Command Line Tools \(CLT\) does not support (macOS [0-9.]+)", brew_text)
            cause = (" | CAUSE: this Mac's Command Line Tools are older than %s, so Homebrew refuses every source "
                     "install; FIX: update them in System Settings > Software Update, or `sudo rm -rf "
                     "/Library/Developer/CommandLineTools && sudo xcode-select --install`, then run the step again"
                     % clt.group(1)) if clt else ""
            raise Failed("the brew install check (tools/ops/install_checks.sh brew) exited %d: %s (%s)%s" % (
                rc, " | ".join(ln for ln in lines if ln.startswith(("- brew", "result:"))) or "no SUMMARY.md",
                self.rel / "logs" / "brew-check.log", cause), kind="dependency" if clt else "product")
        if VT.install_artifacts(run_dir) != want:
            raise Failed("the brew install check installed other wheels (%s) than the release's dist/macos/SHA256SUMS "
                         "(%s)" % (VT.install_artifacts(run_dir)[:12] or "none", want[:12]))
        rc, written = VT.write_brew(self.repo, run_dir, job="laptop")
        if rc != 0:
            raise Failed("the brew row (%s): %s" % (run_dir, written))
        return "brew install check green (%s/%s)" % (LATEST_DIR, VT.INSTALL_TABLE)
