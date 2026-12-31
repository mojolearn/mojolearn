# SPDX-License-Identifier: Apache-2.0
"""THE CARRY: each part keyed on what it consumes (lane w501, 2026-12-18; AGENTS.md "Every check runs once per
content"). tools/release_tool/; the command is tools/release_capi.py.

The 0.9.1 release froze six times in a day and every freeze reran both GPU gates whole. A green part of a freeze is
kept in the release's state (state["carry"], per version: never across versions) under the CONTENT KEY of what it
consumed, and a later freeze of the same version takes it when its key is equal, keeping its evidence document as this
freeze's. `--redo <step>` and `--record-all` take nothing.

    part                   its key (what it consumed)                              carried when
    column cuda, hip       column_key: the column's library set in the Linux       the key equals an earlier green
    and metal              wheels by SHIPPED BYTES (its front, its units, every    freeze's, the kept evidence still
                           other file of mojolearn/lib/ of every wheel by wheel:   hashes the same, it ran on the gate's
                           sha256 each), its rows of columns.json and units.json,  GPU model with no owed lane
                           the verify harness, COLUMN_RUNNER, version, column
    column cpu-arm64-macos as a column, over the macOS wheel's CPU library set,    the key equals an earlier green
                           with the workflow .github/workflows/cpu-column.yml      freeze's, the kept evidence still
                           (lane w525: an unchanged macOS CPU library is not       hashes the same, no owed lane
                           run again, nothing is dispatched)
    gate smoke (vendor)   smoke_key: sha256 of the staged SHA256SUMS, the         as a column
                           libraries it verifies and must choose, SMOKE_RUNNER
    gate fast table        fast_key: the fast library set and FAST_RUNNER; then    every row passed and every program
                           the program keys (verdict_table.carry_fast_table)       key is the kept table's
    gate fast rows         tools/release_tool/fast_rows.py rows_key                per check, inside the job
    macOS wheel smoke      macos_smoke_key: the macOS wheel, the modes, the runner the key is equal

A carried part's kept files (carry/) are hashed when taken and again at admit and publish (gates.carried_problems). A
part keeps what its key was made of (`_key_inputs`), so the reason a later freeze gives for not carrying it names the
files that moved (base.inputs_changed). A part that runs red drops a green entry of the same key. No key reads a file of
this package: a change to the release tool moves no key.
"""

from .base import *  # noqa: F401,F403


def library_identity(data):
    """WHAT A VERIFICATION IS BOUND TO (Andrew, 2026-12-19: "shouldn't it just be the library everywhere?"): the
    library's CONTENT IDENTITY, one rule on every platform (tools/ops/content_identity.py, where the rule, its list of
    identifier-only fields and each field's proof are): the sha256 of the library file with the linker's build id
    (ELF), LC_UUID and the code signature blob (Mach-O) read as zeros and EVERYTHING else in it, run paths and load
    commands included. A file that reader does not fully understand keeps every byte (a `file:` word). What ships is
    another layer and is not touched by this: every shipped file's whole-file sha256 is in the freeze manifest and the
    seal and is hashed again at admit and at publish."""
    import content_identity   # tools/ops is on sys.path (base)
    return content_identity.identity(bytes(data))


class Carry:
    # ---- THE CARRY (lane w501; the module note): a green part of a freeze, kept under the content key it consumed
    @property
    def redo_steps(self):
        return set(s for s in (getattr(getattr(self, "args", None), "redo", "") or "").split(",") if s)

    @property
    def retry_steps(self):
        """--retry <steps> (lane w506): submitted again with unchanged inputs; unlike --redo, THE CARRY stands."""
        return set(s for s in (getattr(getattr(self, "args", None), "retry", "") or "").split(",") if s)

    def carried(self, name, key, step):
        """(entry, why): the carried green part NAME of an earlier freeze of this version whose key is KEY, or (None,
        why it runs). Nothing is carried for a step given to --redo, under --record-all, with no key, or when the kept
        evidence document is gone."""
        if step in self.redo_steps:
            return None, "--redo %s" % step
        if self.record_all:
            return None, "--record-all"
        if not key:
            return None, "its inputs are not there yet"
        entry = (self.state.get("carry") or {}).get(name)
        if not entry:
            return None, "no green %s in a freeze of %s yet" % (name, self.version)
        if entry.get("version") != self.version:
            return None, "the green %s is of %s, not %s" % (name, entry.get("version"), self.version)
        if entry.get("key") != key:
            return None, "its inputs changed since the green run at %s%s" % (
                str(entry.get("commit"))[:12],
                inputs_changed(entry.get("inputs"), self.__dict__.get("_key_inputs", {}).get(key)))
        # (audit w501a) the kept evidence is still the bytes that were kept: a pointer to a deleted or edited file is
        # refused (the part runs)
        for f in ("report", "record", "table"):
            if entry.get(f) and (not Path(entry[f]).exists() or self.kept_sha(entry[f]) != entry.get(f + "_sha256")):
                return None, "the kept evidence of %s is gone or changed (%s)" % (name, entry[f])
        if name.startswith("column:") and not entry.get("report"):
            return None, "the green %s kept no evidence document" % name
        # (audit w501a) a gate part is carried only for the vendor's gate GPU model: one that ran on another is not
        vendor = self.gate_vendor(name)
        if vendor and GATE_GPU[vendor] not in (entry.get("gpu") or ""):
            return None, "the green %s ran on %s, not the %s gate's %s" % (
                name, (entry.get("gpu") or "an unrecorded GPU")[:60], vendor, GATE_GPU[vendor])
        return entry, "carried from the freeze at %s (%s): same library content" % (
            str(entry.get("commit"))[:12], entry.get("tag") or "-")

    @staticmethod
    def gate_vendor(name):
        """The GPU gate a carried part NAME belongs to (column:cuda -> nvidia, smoke:amd, fast:nvidia), None else."""
        kind, _, what = name.partition(":")
        if kind == "column":
            src = COLUMNS.get(what, ("", ""))[0]
            return src[len("gate-"):] if src.startswith("gate-") else None
        return what if kind in ("smoke", "fast", "linked", "fastrows", "devices") and what in GATE_GPU else None

    @staticmethod
    def kept_sha(path):
        """sha256 of a kept file, or of a kept directory (every file's path and sha256 in path order)."""
        path = Path(path)
        if path.is_dir():
            return files_digest(path, [p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()])
        return sha256(path) if path.is_file() else ""

    def carry_put(self, name, key, report=None, record=None, table=None, **info):
        """Keep a GREEN part (never called for a red one) under its KEY: its evidence document and column record (a fast
        part: its table directory) copied to the release's carry/ directory with their sha256 (a later freeze keeps them
        as its own; carried and admit re-hash them), with the commit, the box tag and the GPU it ran on."""
        if not key:
            return
        if name.startswith("column:") and key not in self.__dict__.get("_key_inputs", {}):
            try:
                self.column_key(name.split(":", 1)[1])   # (computed in this run too: what the key is made of is kept)
            except (Failed, OSError, ValueError, KeyError, zipfile.BadZipFile):
                pass
        # (lane w506) `commit`: the commit the part ran at, which is what its rows and tables are written for (THE
        # CHECKS COMMIT, state.checks: the frozen commit unless a --retool moved it); `source`: the frozen commit
        entry = dict(info, key=key, version=self.version, commit=self.checks, source=self.commit, at=now())
        # (lane w506) what the key was made of, when this run computed it (library_set_key): for the next freeze's reason
        if self.__dict__.get("_key_inputs", {}).get(key):
            entry["inputs"] = self.__dict__["_key_inputs"][key]
        keep = self.dir / "carry"
        for field, path in (("report", report), ("record", record), ("table", table)):
            if path and Path(path).exists():
                keep.mkdir(parents=True, exist_ok=True)
                dst = keep / ("%s-%s%s" % (name.replace(":", "-"), key[:16], "".join(Path(path).suffixes)
                                           if Path(path).is_file() else ""))
                if dst.is_dir():
                    shutil.rmtree(dst)
                (shutil.copytree if Path(path).is_dir() else shutil.copy2)(path, dst)
                entry[field] = str(dst)
                entry[field + "_sha256"] = self.kept_sha(dst)
        self.state.setdefault("carry", {})[name] = entry
        self.save()

    def carry_drop(self, name, key):
        """(audit w501a) A part that ran RED under KEY: a green entry of the same key is dropped, so a later freeze
        runs it again (never a green of the same inputs carried past a red)."""
        entry = (self.state.get("carry") or {}).get(name)
        if key and entry and entry.get("key") == key:
            del self.state["carry"][name]
            self.save()

    def library_files(self, platform):
        """{library file: sha256} of every library the PLATFORM's wheels of this freeze ship (mojolearn/lib/): the
        sha256 of the bytes, and for a packed set's archive its members' (columns.json "packs", which the audit and
        every unpack check against the bytes). Read in a thread pool, one wheel a thread; kept for this run."""
        return self._library_scan(platform)[0]

    def library_meta(self, platform):
        """(columns.json "columns" rows, units.json "units" rows) of the PLATFORM's wheels of this freeze."""
        return self._library_scan(platform)[1]

    def _library_scan(self, platform):
        """(files, (column rows, unit rows)): library_files' map, where a front or a unit is named by its file name and
        every other file of mojolearn/lib/ by "<wheel>/<file>" (audit w501a: two wheels may each ship a runtime library
        of one name; by file name alone the second hid the first), and the two manifests' rows."""
        cache = self.__dict__.setdefault("_library_files", {})
        loaded = self.__dict__.setdefault("_library_loaded", {}).setdefault(platform, {})
        wheels = sorted(self.dist(platform).glob("*.whl"))
        stamp = tuple((str(w), w.stat().st_size, w.stat().st_mtime_ns) for w in wheels)
        if cache.get(platform, (None,))[0] == stamp:
            return cache[platform][1], cache[platform][2]

        def one(wheel):
            found, packs, columns, units = {}, {}, [], []
            with zipfile.ZipFile(wheel) as z:
                names = [n for n in z.namelist() if n.startswith("mojolearn/lib/") and not n.endswith("/")]
                for n in names:
                    if Path(n).name == "columns.json":
                        doc = json.loads(z.read(n))
                        packs.update({p.get("archive"): p for p in doc.get("packs") or []})
                        columns += [c for c in doc.get("columns") or [] if isinstance(c, dict)]
                    elif Path(n).name == CW.UNITS_FILE:
                        units += [u for u in json.loads(z.read(n)).get("units") or [] if isinstance(u, dict)]
                for n in names:
                    base = Path(n).name
                    if base in ("columns.json", CW.UNITS_FILE):
                        continue
                    if CW.PS.ARCHIVE_RE.match(base):
                        found[base] = ("pack", base)
                        continue
                    h = hashlib.sha256()
                    if CW.LIB_RE.match(base) or CW.UNIT_RE.match(base):
                        # THE TWO LAYERS (library_identity): a core library is read whole, for its sha256 (what
                        # ships) and for its content identity (what a verification is bound to)
                        data = z.read(n)
                        h.update(data)
                        loaded[base] = library_identity(data)
                        del data
                    else:
                        with z.open(n) as fh:
                            for block in iter(lambda: fh.read(1 << 22), b""):
                                h.update(block)
                    name = base if (CW.LIB_RE.match(base) or CW.UNIT_RE.match(base)) else "%s/%s" % (wheel.name, base)
                    found[name] = h.hexdigest()
            return found, packs, columns, units
        files, packs, columns, units = {}, {}, [], []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(wheels), os.cpu_count() or 1))) as pool:
            for found, p, c, u in pool.map(one, wheels):
                files.update(found)
                packs.update(p)
                columns += c
                units += u
        for base, value in list(files.items()):
            if isinstance(value, tuple):
                del files[base]
                row = packs.get(base)
                if row is None:
                    raise Failed("%s ships the packed set %s with no row in columns.json" % (platform, base))
                for m in row.get("members") or []:
                    files[m["file"]] = m["sha256"]
                    # THE TWO LAYERS for a packed library too (lane w521, 2026-12-20: the `identical` sets are packed
                    # now, and a verification is bound to the library's CONTENT IDENTITY, tools/ops/
                    # content_identity.py): the row carries each member's content identity, written at pack time from
                    # the member's bytes and read back from the bytes by the wheel audit (capi_wheel.py pack_problems:
                    # "content identity ... is not that of its bytes"), so a repack that changes only an identifier
                    # moves no key, exactly as for a library shipped as a plain file
                    if m.get("identity"):
                        loaded[m["file"]] = m["identity"]
        cache[platform] = (stamp, files, (columns, units))
        return files, (columns, units)

    def library_set_key(self, platform, library, runner, **more):
        """THE CONTENT KEY of a part that runs the core library LIBRARY of PLATFORM's wheels: sha256 over the version,
        the library set it loads (its front, its units, every other file of mojolearn/lib/ in every wheel of the
        platform: the runtime, the owned math, the selector; sha256 each), its rows of columns.json and units.json
        (audit w501a: what the manifests say of those files, which unit serves what, is read at run time), the verify
        harness (release_changed.harness_digest) and every file of RUNNER (files_digest) in the frozen tree, and MORE.
        "" when LIBRARY's front is not in this freeze's wheels."""
        files = self.library_files(platform)
        front = next((f for f in files if CW.LIB_RE.match(f) and f.rsplit(".", 1)[0] == "lib" + library), None)
        if front is None:
            return ""
        suffix = front[len("libmojolearn_core"):]
        # A VERIFICATION IS BOUND TO THE LIBRARY'S CONTENT IDENTITY (library_identity; tools/ops/content_identity.py:
        # one rule on every platform). A front or a unit is in the key by that identity, so a relink, a re-sign or a
        # repack that changes only an identifier (a build id, a UUID, a signature) moves no key and asks for no
        # verification; any other byte is another identity. The file's own sha256 is still what the freeze manifest
        # holds and what admit and publish hash again. Where a manifest row names a file's sha256, the key reads the
        # same file's content identity in its place; every other word of a row is in the key as it is.
        loaded = self.__dict__.get("_library_loaded", {}).get(platform, {})
        mine = {f: loaded.get(f, h) for f, h in files.items()
                if f == front or (CW.UNIT_RE.match(f) and CW.UNIT_RE.match(f).group(2) == suffix)
                # EVERY OTHER FILE OF lib/ (the runtime, the owned math, the selector, a file nobody listed) but the ones
                # no verification loads or runs (tools/ops/package_parts.py NOT_VERIFIED: the native command line). What
                # this key carries, the columns (tools/ops/core_verify_column.sh), the fast checks and the device checks,
                # opens the libraries itself and never starts lib/mojolearn, so its bytes change no recorded answer; the
                # smokes' keys (smoke_key, macos_smoke_key) are the whole wheels', the program's bytes included. The
                # catalog is not under lib/ and not in this key: the verify's catalog tests read the small one each test
                # writes, never the package's
                or ("/" in f and f.rsplit("/", 1)[-1] not in CW.PP.NOT_VERIFIED)}
        columns, units = self.library_meta(platform)
        swap = {files[f]: d for f, d in loaded.items() if f in files}

        def as_loaded(value):
            if isinstance(value, dict):
                return {k: as_loaded(v) for k, v in value.items()}
            if isinstance(value, list):
                return [as_loaded(v) for v in value]
            return swap.get(value, value) if isinstance(value, str) else value
        columns, units = as_loaded(columns), as_loaded(units)
        rows = dict(columns=sorted((c for c in columns if c.get("library") == library or c.get("file") == front),
                                   key=lambda c: json.dumps(c, sort_keys=True)),
                    units=sorted((u for u in units if u.get("file") in mine or front in (u.get("front"), )
                                  or library in (u.get("front"), u.get("library"))),
                                 key=lambda u: json.dumps(u, sort_keys=True)))
        doc = dict(more, version=self.version, library=library, libraries=mine, manifests=rows,
                   harness=CHANGED.harness_digest(self.repo), runner=files_digest(self.repo, runner))
        key = hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()
        # (lane w506) WHAT THE KEY WAS MADE OF, kept with a carried part so a later freeze can say exactly which input
        # moved (inputs_changed): each library file's sha256, each runner file's, the harness and the manifests' digest
        self.__dict__.setdefault("_key_inputs", {})[key] = dict(
            libraries=dict(mine), runner_files=files_map(self.repo, runner), harness=doc["harness"],
            manifests=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(), version=self.version)
        return key

    def column_key(self, column):
        """THE COLUMN'S CONTENT KEY (library_set_key): the column's library set in its platform's wheels
        (release_targets.column_platform: metal and cpu-arm64-macos the macOS wheel's, the others the Linux wheels'),
        its manifests' rows, the harness and COLUMN_RUNNER (a column run on a GitHub runner also its workflow,
        CPU_COLUMN_WORKFLOW: lane w525), the version and the column word. "" when its front is not in this freeze's
        wheels."""
        runner = COLUMN_RUNNER + ((".github/workflows/" + CPU_COLUMN_WORKFLOW,)
                                  if column in CW.RT.runner_columns() else ())
        return self.library_set_key(CW.RT.column_platform(column), COLUMNS[column][1], runner, column=column)

    def smoke_key(self, vendor):
        """THE INSTALLED SMOKE'S KEY of VENDOR's gate (audit w501a; was the Linux wheels' SHA256SUMS alone): the staged
        wheels (the sha256 of their SHA256SUMS: every wheel byte, the adapter's Python included), the libraries it
        verifies and imports and the one it must choose (GATE_COLUMNS, CAPI_EXPECT_AUTO), and SMOKE_RUNNER. "" before
        stage-linux."""
        sums = self.state.get("linux_sums_sha256") or ""
        if not sums:
            return ""
        doc = dict(version=self.version, vendor=vendor, wheels=sums, columns=GATE_COLUMNS[vendor],
                   expect_auto=GATE_COLUMNS[vendor][0], verify="quick", runner=files_digest(self.repo, SMOKE_RUNNER))
        return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()

    def macos_smoke_key(self):
        """THE macOS WHEEL SMOKE'S KEY (audit w501a): the wheel (the sha256 of dist/macos/SHA256SUMS), the modes it
        imports, MAC_SMOKE_RUNNER. "" before build-macos."""
        sums = self.macos_artifacts()
        if not sums:
            return ""
        doc = dict(version=self.version, wheels=sums, modes=self.args.modes or "identical,fast",
                   runner=files_digest(self.repo, MAC_SMOKE_RUNNER))
        return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()

    def fast_key(self, vendor):
        """THE FAST CHECKS' KEY of VENDOR's gate (audit w501a): the fast library set (library_set_key of the vendor's one
        *_fast library) and FAST_RUNNER. The programs are rebuilt at every commit, so a fast table carried under this
        key is still refused unless no source a fast check reads moved since it ran (verdict_table.carry_fast_table)."""
        return self.library_set_key("linux", GATE_COLUMNS[vendor][-1], FAST_RUNNER, vendor=vendor, part="fast")

    def devices_key(self, vendor):
        """THE DEVICE CHECKS' KEY of VENDOR's gate, or of this Mac's Metal column (VENDOR "macos") (lane w506): every
        `identical` library set the device column's checks run beside (the vendor's columns but its fast one; Metal's
        one), the CPU library set, and FAST_RUNNER (the same job scripts select, run and write these checks). The
        check programs are compiled at the checks commit, so a device table carried under this key is still refused
        unless no file a device check reads moved since it ran (verdict_table.carry_device_table). "" before the
        wheels exist."""
        platform = "macos" if vendor == "macos" else "linux"
        libraries = [COLUMNS["metal"][1]] if vendor == "macos" else [
            c for c in GATE_COLUMNS[vendor] if not c.endswith("_fast")]
        sets = {lib: self.library_set_key(platform, lib, FAST_RUNNER, vendor=vendor, part="devices")
                for lib in libraries}
        host = self.library_set_key(platform, COLUMNS["cpu"][1], (), part="devices-host")
        if not host or not sets or not all(sets.values()):
            return ""
        return hashlib.sha256(json.dumps({"sets": sets, "host": host, "vendor": vendor},
                                         sort_keys=True).encode()).hexdigest()
