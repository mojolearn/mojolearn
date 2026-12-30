# SPDX-License-Identifier: Apache-2.0
"""AN UNCHANGED RELEASE REQUIRES ZERO RECOMPILATION AND ZERO UNNECESSARY IDENTITY VERIFICATION, as a proof that can
fail (lane w506, 2026-12-19; the review's item 5, Andrew: do it now). tools/release_tool/; the command is
tools/release_capi.py.

    pixi run release <version> --plan --expect-unchanged

For a re-freeze or a --retool at a commit that changes no input of a shipped file, it prints one line per part with
what ran or will run and what was carried and from where, and exits:
    0   every count is known and is zero: 0 shipped inputs changed, 0 units compiled on Linux, 0 on the Mac, 0 fronts
        relinked, 0 verify lanes on cpu / cpu-arm64-macos / cuda / hip / metal, 0 fast checks, 0 device checks,
        0 box jobs, 0 files uploaded (each one is on its release with its sha256)
    1   a count is not zero: the line names the part, the count and the reason (which file, which unit, which check)
    2   a count is not known yet (a build of this freeze has not run): the line says which step gives it

Where each number is from, none of it an estimate:
    shipped inputs   git: the paths that differ between the previous freeze's source commit and this one, less
                     RETOOL_MAY_CHANGE (base.py: what no shipped file is built from)
    units compiled   the builds' own summary lines of THIS freeze: `unit_store: <target> <mode>: libraries N: fetched
                     F ..., built B` in the Linux build's results, `units: N reused, M compiled` in the Apple build's
                     builds.txt (a build that did not use the store counts every unit as compiled)
    fronts relinked, libraries changed
                     the freeze manifests: each library's content identity (carry.library_identity;
                     tools/ops/content_identity.py) against the previous freeze's
    verify lanes     per column: 0 when the column is carried (THE CARRY, by its key); else the lanes of the units
                     whose library content changed (the verify index, release_changed.index_lanes); every lane when
                     there is no earlier freeze to compare with
    fast checks      0 when the gate's fast table is in the evidence table or carried; else the programs whose key
                     moved (verdict_table.fast_programs_moved); every check when no program keys are kept
    device checks    0 when the device table is there or carried; else the release checks of the column
    box jobs         the gates whose plan submits a job
    uploads          the files of this freeze's manifest that its sealed releases do not hold yet
The freeze before this one is the last entry of state["freezes"] (a --refreeze set it aside); after a --retool it is
this freeze itself before the move (the bytes did not change, so the builds' lines and the manifest are the same).
"""

from .base import *  # noqa: F401,F403

UNIT_STORE_LINE = re.compile(r"^unit_store: (\S+) (\S+): libraries (\d+): fetched (\d+)\b.*?\bbuilt (\d+)", re.M)
APPLE_UNITS_LINE = re.compile(r"units: (\d+) reused, (\d+) compiled")
APPLE_NOT_COUNTED = re.compile(r"units: (every unit compiled|not counted)")
UNKNOWN = None


def shipped_inputs(changed):
    """The paths of CHANGED that a shipped file is built from: every path RETOOL_MAY_CHANGE does not allow."""
    return sorted(p for p in changed
                  if not any(p == a or (a.endswith(("/", "_")) and p.startswith(a)) for a in RETOOL_MAY_CHANGE))


def changed_libraries(then, now):
    """{platform: [library file]} whose content identity in NOW (a freeze manifest's "content") is not THEN's, or that
    THEN does not hold."""
    out = {}
    for platform, files in sorted((now or {}).items()):
        was = (then or {}).get(platform) or {}
        moved = sorted(f for f, d in files.items() if was.get(f) != d)
        if moved:
            out[platform] = moved
    return out


def unit_of(library_file):
    """The verify unit a library file serves (libmojolearn_unit_<unit>_<target>_<mode>.so -> <unit>), None for a
    front or a helper."""
    m = CW.UNIT_RE.match(library_file)
    return m.group(1) if m else None


def lanes_to_run(moved_files, index, column_suffix):
    """(lanes, units): the lanes of the units among MOVED_FILES that belong to the column whose library suffix is
    COLUMN_SUFFIX (`_sm_89_identical.so`), by the verify INDEX {unit: [lane]}. A moved FRONT of the column runs every
    lane of the column (the front is in every lane's path)."""
    mine = [f for f in moved_files if f.endswith(column_suffix)]
    if any(unit_of(f) is None for f in mine):
        return sum(len(v) for v in index.values()), sorted(index)
    units = sorted({unit_of(f) for f in mine})
    return sum(len(index.get(u, ())) for u in units), units


def report(facts):
    """(lines, exit code) from FACTS, a dict the release gathers (Unchanged.unchanged_facts) or a test writes:
    shipped_inputs [path]; linux_compiled, macos_compiled (int or None: not known yet) with *_from (words);
    relinked [front file]; lanes {column: (count or None, words)}; fast {vendor: (count or None, words)};
    devices {vendor: (count or None, words)}; box_jobs [gate]; uploads (count or None, words)."""
    rows = []
    row = lambda part, count, words: rows.append((part, count, words))   # noqa: E731
    paths = facts.get("shipped_inputs") or []
    row("shipped inputs changed", len(paths), ", ".join(paths[:6]) + (" ..." if len(paths) > 6 else "")
        if paths else facts.get("compared", "none"))
    row("units compiled on Linux", facts.get("linux_compiled", UNKNOWN), facts.get("linux_from", ""))
    row("units compiled on the Mac", facts.get("macos_compiled", UNKNOWN), facts.get("macos_from", ""))
    relinked = facts.get("relinked")
    row("fronts relinked", UNKNOWN if relinked is None else len(relinked),
        ", ".join(relinked or []) or facts.get("relinked_from", "every front is the earlier freeze's bytes"))
    for column, (count, words) in sorted((facts.get("lanes") or {}).items()):
        row("verify lanes on %s" % column, count, words)
    for vendor, (count, words) in sorted((facts.get("fast") or {}).items()):
        row("fast checks on %s" % vendor, count, words)
    for vendor, (count, words) in sorted((facts.get("devices") or {}).items()):
        row("device checks on %s" % vendor, count, words)
    jobs = facts.get("box_jobs")
    row("box jobs", UNKNOWN if jobs is None else len(jobs), ", ".join(jobs or []) or "every gate is carried whole")
    count, words = facts.get("uploads") or (UNKNOWN, "")
    row("files uploaded", count, words)
    width = max(len(r[0]) for r in rows)
    lines = ["%-*s  %-9s %s" % (width, part, "not known" if count is UNKNOWN else count, words)
             for part, count, words in rows]
    unknown = [part for part, count, _w in rows if count is UNKNOWN]
    nonzero = [part for part, count, _w in rows if count not in (UNKNOWN, 0)]
    if nonzero:
        lines.append("NOT UNCHANGED: %s" % "; ".join(nonzero))
        return lines, 1
    if unknown:
        lines.append("NOT PROVEN YET: %s (run the release to the step each line names, then ask again)" % "; ".join(unknown))
        return lines, 2
    lines.append("UNCHANGED: nothing was compiled, nothing was verified again, nothing was uploaded; every part is "
                 "carried by its key")
    return lines, 0


class Unchanged:
    def earlier_freeze(self):
        """(source commit, freeze manifest) of the freeze before this one: the last set aside by a --refreeze that
        sealed a manifest; (None, {}) when there is none."""
        for f in reversed(self.state.get("freezes") or []):
            if (f.get("freeze_manifest") or {}).get("content"):
                return f.get("commit"), f["freeze_manifest"]
        return None, {}

    def linux_compiled(self):
        """(units compiled, words) from the Linux build's own lines of this freeze; (None, why) before it ran."""
        logs = sorted((self.rel / "linux-build").rglob("*.log")) if (self.rel / "linux-build").is_dir() else []
        found = [m for p in logs for m in UNIT_STORE_LINE.finditer(p.read_text(errors="replace"))]
        if not found:
            return UNKNOWN, "no unit_store summary line under %s yet (build-linux)" % (self.rel / "linux-build")
        # (a library's line may be in two logs of one job: the last line per target and mode counts)
        last = {(m.group(1), m.group(2)): m for m in found}
        built = sum(int(m.group(5)) for m in last.values())
        fetched = sum(int(m.group(4)) for m in last.values())
        return built, "%d libraries: %d units fetched from the store, %d compiled (%s)" % (
            len(last), fetched, built, ", ".join("%s %s built %s" % (t, mo, m.group(5)) for (t, mo), m in sorted(
                last.items()) if int(m.group(5))) or "none compiled")

    def macos_compiled(self):
        """(units compiled, words) from the Apple build's builds.txt of this freeze; (None, why) before it ran."""
        path = self.rel / "apple" / "builds.txt"
        if not path.is_file():
            return UNKNOWN, "no %s yet (build-macos)" % path
        text = path.read_text(errors="replace")
        if APPLE_NOT_COUNTED.search(text):
            return UNKNOWN, "the Apple build did not use its store for a library (%s)" % path
        found = APPLE_UNITS_LINE.findall(text)
        if not found:
            return UNKNOWN, "no `units:` line in %s" % path
        return sum(int(c) for _r, c in found), "%d units reused, %d compiled (%s)" % (
            sum(int(r) for r, _c in found), sum(int(c) for _r, c in found), path)

    def unchanged_facts(self):
        """What `report` needs, read from this freeze's state, logs, manifests and plans. Runs nothing."""
        facts = {}
        then_commit, then = self.earlier_freeze()
        retooled = self.checks != self.commit
        base = then_commit or self.commit
        tip = self.checks if retooled else self.commit
        if base and tip and base != tip:
            changed = [p for p in git("diff", "--name-only", base, tip, check=False).splitlines() if p.strip()]
            facts["shipped_inputs"] = shipped_inputs(changed)
            facts["compared"] = "none of %d changed paths between %s and %s feeds a shipped file" % (
                len(changed), base[:12], tip[:12])
        else:
            facts["shipped_inputs"] = []
            facts["compared"] = "the same commit as the freeze before (%s)" % (base or "?")[:12]
        facts["linux_compiled"], facts["linux_from"] = self.linux_compiled()
        facts["macos_compiled"], facts["macos_from"] = self.macos_compiled()
        now_manifest = self.state.get("freeze_manifest") or {}
        if retooled and not then:
            then = now_manifest   # a --retool: the bytes are this freeze's own
        moved = changed_libraries(then.get("content"), now_manifest.get("content")) if now_manifest.get("content") else None
        if moved is None:
            facts["relinked"], facts["relinked_from"] = None, "the candidate step writes the manifest"
        elif not then.get("content"):
            facts["relinked"] = sorted(f for files in now_manifest["content"].values() for f in files
                                       if unit_of(f) is None)
        else:
            facts["relinked"] = sorted(f for files in moved.values() for f in files if unit_of(f) is None)
        index = CHANGED.index_lanes()
        every = sum(len(v) for v in index.values())
        all_moved = [f for files in (moved or {}).values() for f in files]
        facts["lanes"], facts["fast"], facts["devices"], jobs = {}, {}, {}, []
        facts["lanes"]["cpu"] = self.cpu_lanes(index)
        for vendor in GATE_COLUMNS:
            step = "gate-" + vendor
            try:
                plan = self.gate_plan(vendor)
            except (Owed, Failed, OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
                for c in (c for c, (src, _l) in COLUMNS.items() if src == step):
                    facts["lanes"][c] = (UNKNOWN, "the gate's plan cannot be read yet (%s)" % str(e)[:120])
                facts["fast"][vendor] = facts["devices"][vendor] = (UNKNOWN, "the gate's plan cannot be read yet")
                jobs = None
                continue
            done = self.done(step)
            runs = False
            for c, (_key, entry, why) in plan["columns"].items():
                if entry or done:
                    facts["lanes"][c] = (0, why if entry else "the gate is done for this freeze")
                else:
                    suffix = "_%s.so" % COLUMNS[c][1][len("mojolearn_core_"):]
                    n, units = (every, sorted(index)) if moved is None or not then.get("content") else lanes_to_run(
                        all_moved, index, suffix)
                    facts["lanes"][c] = (n, "%s: the units %s" % (why, ", ".join(units[:8]) or "none"))
                    runs = True
            fast_carried = not plan["fast"] or bool(plan["fast_carry"][1])
            if fast_carried or done:
                facts["fast"][vendor] = (0, plan["fast_carry"][2] if plan["fast"] else "in the evidence table")
            else:
                programs = (self.state.get("fast_programs") or {}).get(self.fast_target(vendor))
                kept = ((self.state.get("carry") or {}).get("fast:" + vendor) or {}).get("programs")
                names = VT.fast_programs_moved(kept, programs) if kept and programs else ["every fast check"]
                facts["fast"][vendor] = (len(names), ", ".join(names[:6]))
                runs = True
            dev = plan.get("devices_carry") or ("", None, "")
            if not plan.get("devices") or dev[1] or done:
                facts["devices"][vendor] = (0, dev[2] if plan.get("devices") else "in the evidence table")
            else:
                checks = VT.release_gate_checks(self.repo)
                facts["devices"][vendor] = (len(checks), "; ".join(plan["devices"][:2]))
                runs = True
            if (runs or not plan["smoke"][1] or plan["linked"]) and not done and jobs is not None:
                jobs.append(step)
        facts["box_jobs"] = jobs
        key = self.column_key("metal") if self.dist("macos").is_dir() else ""
        entry, why = self.carried("column:metal", key, "smoke-macos") if key else (None, "the macOS wheel is not built")
        if entry or self.done("smoke-macos"):
            facts["lanes"]["metal"] = (0, why if entry else "smoke-macos is done for this freeze")
        elif not key:
            facts["lanes"]["metal"] = (UNKNOWN, why)
        else:
            facts["lanes"]["metal"] = (every, why)
        # (lane w525) the CPU columns on GitHub's runners (cpu-arm64-macos): carried by their key, or every lane (the
        # run takes no unit from a prior: the column runs whole when it runs)
        for c in CW.RT.runner_columns():
            platform = CW.RT.column_platform(c)
            key = self.column_key(c) if self.dist(platform).is_dir() else ""
            entry, why = self.carried("column:" + c, key, "cpu-runners") if key else (
                None, "the %s wheels are not built" % platform)
            if entry or self.done("cpu-runners"):
                facts["lanes"][c] = (0, why if entry else "cpu-runners is done for this freeze")
            elif not key:
                facts["lanes"][c] = (UNKNOWN, why)
            else:
                facts["lanes"][c] = (every, why)
        facts["uploads"] = self.uploads_left()
        return facts

    def cpu_lanes(self, index):
        """(lanes the CPU column ran, words) from the build job's own plan of this freeze (core-verify/cpu/
        reuse-plan.json: the units it took from a prior record and the ones it ran); (None, why) before it ran."""
        plans = sorted((self.rel / "linux-build").rglob("core-verify/cpu/reuse-plan.json")) \
            if (self.rel / "linux-build").is_dir() else []
        if not plans:
            return UNKNOWN, "no core-verify/cpu/reuse-plan.json yet (build-linux)"
        try:
            plan = json.loads(plans[-1].read_text())
            changed, rows = list(plan.get("changed") or []), plan.get("units") or {}
        except (OSError, ValueError):
            return UNKNOWN, "%s does not parse" % plans[-1]
        # (a changed unit runs only its tests that are not carried: tools/release_changed.py "run")
        return sum(len((rows.get(u) or {}).get("run", index.get(u, ()))) for u in changed), "the units %s ran (%s)" % (
            ", ".join(changed[:8]) or "none", plans[-1].name)

    def uploads_left(self):
        """(files of this freeze not on a sealed release of it yet, words): 0 when the staged releases hold every
        file with its sha256 (state gate_assets: the candidate step sealed them; a file is never sent twice)."""
        manifest = (self.state.get("freeze_manifest") or {}).get("files")
        if not manifest:
            return UNKNOWN, "the candidate step writes the manifest"
        sealed = {Path(n).name: h for n, h in (self.state.get("gate_assets") or {}).items()}
        left = sorted(n for n, h in manifest.items() if sealed.get(n) != h)
        return len(left), ", ".join(left[:6]) or "every file is on %s with its sha256" % self.gate_tag

    def expect_unchanged(self):
        """`--plan --expect-unchanged`: print the report, return its exit code."""
        lines, code = report(self.unchanged_facts())
        print("\nAN UNCHANGED RELEASE (%s %s%s):" % (self.version, (self.commit or "unfrozen")[:12],
                                                     ", checks %s" % self.checks[:12] if self.checks != self.commit else ""))
        for line in lines:
            print("  " + line)
        return code
