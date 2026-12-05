#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE RELEASE RUN ON THE BUILT WHEELS (Andrew 2026-11-05): tools/release.py --identity-on-wheels.

Default OFF until the orchestrator has run it once; without the option nothing here changes a step. With it:

  macos-build, linux-pack  the wheels, as before;
  gate-nvidia / gate-amd   ONE box job per vendor (tools/ops/release_gate.py --identity-columns): the exact wheels
                           installed (sha256 checked), the owed identity lanes recorded from them
                           (tools/identity_wheel_record.py; the NVIDIA columns are --nvidia-columns, each on its
                           own GPU when the pod has several), then the device checks (install/load and kernel-set
                           selection, the compiled autograd checks and entries, the adapters, the installed-runtime
                           units) with the gate's identity-lane jobs dropped (--no-identity-lanes): nothing twice;
  gate-apple               the Apple column from the installed macOS wheel, then the adapters and runtime-apple,
                           in one step under the Metal lock (macos-smoke runs nothing: its self-test lanes are in
                           the Apple column);
  identity-cpu             the cpu column and every CPU check on GitHub's free runners
                           (.github/workflows/cpu-identity-gate.yml mode wheel), waited on and fetched like a leg;
  identity-admit           every fetched column (NVIDIA, PTX, AMD, Apple, CPU) admitted at once
                           (tools/admit_identity_columns.sh compares them; NVIDIA == AMD) on ref/<commit12> from the
                           frozen source, the admitted table repacked into the core and macOS wheels data-only
                           (tools/wheel_table_repack.py, every other member checked by digest), and the ledger told
                           to judge identity at the admission commit (source-equal to the freeze:
                           MOJOLEARN_IDENTITY_REFERENCE_AT, tools/release_requirements.py);
  publish-*                the repacked core and macOS wheels, the plugins as built.

Reuse is by family (AGENTS.md part 4, Andrew 2026-11-28; tools/release_families.py): a lane records only when its
family records (the family builds, shared builds, or its kept columns do not rest on the shipped bytes), decided
here from the reuse plan before any rental and passed to every recorder as --record-families; the check units and
runtime units by their own content-keyed receipts; a vendor with no lane owed AND whose gate already passed for
these exact wheel bytes rents nothing (REUSED n / RUN 0, no rental). --rebuild-all records every lane and runs every
unit. No step after the first publish runs a lane (release.DEVICE_LANE_STEPS).
Tests: tools/test_release_identity_wheels.py (no box, no network, no GitHub).
"""
import datetime as dt
import hashlib
import json
import shutil
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = "identity-wheels.json"
#: the admission tooling run from HEAD inside the frozen admission tree (admit_records; never committed there)
ADMIT_TOOLING = ("tools/admit_identity_columns.sh", "tools/identity_columns.py", "tools/release_content_key.py",
                 "tools/admit_batch_decl.py",
                 # the reuse-check's record-output list (RECORD_OUTPUTS: the verify references admitted in the same
                 # commit); the frozen copy predates them (0.9.0 resume 2026-12-02 refused on the light reference)
                 "tools/identity_at_freeze.py",
                 # the identity ledger and training-column writer the script runs after the table is published (lane
                 # verify-ships, 2026-12-02); it reads the tree's bindings/mojolearn/_verify_ledger.py
                 "tools/identity_ledger.py")
#: the default NVIDIA columns: what main records today (the native sm_89 column and the PTX column)
DEFAULT_NVIDIA_COLUMNS = ("nvidia", "ptx")
#: the device slug of each vendor's column labels (MOJOLEARN_IDENTITY_LABEL_<VENDOR> overrides); only the label
#: prefix decides the device class (identity_columns.label_class), so the slug never changes reuse
DEFAULT_LABEL_DEVICE = {"nvidia": "l40s", "amd": "mi325x"}
CPU_WORKFLOW = "cpu-identity-gate.yml"
#: GitHub jobs in the cpu column matrix (each records its share of the owed lanes with nproc/3 workers)
CPU_SHARDS = 4
REFERENCE_ENV = "MOJOLEARN_IDENTITY_REFERENCE_AT"



#: where the measurement smoke's own box job lands under a gate's out (tools/ops/release_gate.py --job measuresmoke)
#: where the measurement smoke's own box job (gone 2026-11-08) landed its summary; read only when the one gate job's
#: <gate out>/measuresmoke/ has none (a gate of an earlier freeze)
MEASURE_JOB_DIR = "measuresmoke-job"


def measure_smoke_summary(output):
    """<gate out>/measuresmoke/measuresmoke.json: the one gate job runs the smoke last and its final upload brings
    it home there (tools/ops/release_gate_job.sh phase measuresmoke)."""
    import release_measurement_smoke as MS
    path = Path(output) / "measuresmoke" / MS.SUMMARY
    legacy = Path(output) / MEASURE_JOB_DIR / "measuresmoke" / MS.SUMMARY
    return legacy if not path.is_file() and legacy.is_file() else path


def measure_smoke_errors(output):
    """['measuresmoke: ...'] unless the measurement smoke's own box job's summary passes
    (tools/release_measurement_smoke.py)."""
    import release_measurement_smoke as MS
    return ["measuresmoke: " + e for e in MS.summary_errors(read_json(measure_smoke_summary(output)))]


def measure_smoke_note(output):
    """'<passed>/<plan> recipes' of a passing measurement smoke summary (for the PASS line)."""
    import release_measurement_smoke as MS
    doc = read_json(measure_smoke_summary(output)) or {}
    c = doc.get("counts") or {}
    return "%s/%s recipes (%s unsupported)" % (c.get(MS.PASS), doc.get("plan_count"), c.get(MS.UNSUPPORTED, 0))

class StepFailed(RuntimeError):
    """Replaced by tools/release.py with its own StepFailed (release.py binds it at import), so a refusal here
    is the release's ordinary failed step."""


def write_json(path, doc):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
TABLE = "bindings/mojolearn/verify_reference/table.json"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def summary_errors(doc, columns):
    """Why an identity-wheels.json does not prove its columns recorded, or []."""
    if not doc or doc.get("schema") != "mojolearn.identity-wheels.v1":
        return ["no identity-wheels summary"]
    errors = []
    got = set((doc.get("columns") or {}).keys())
    if got != set(columns):
        errors.append("columns %s, not %s" % (sorted(got), sorted(columns)))
    for col, row in sorted((doc.get("columns") or {}).items()):
        if row.get("rc") != 0:
            errors.append("%s exited %s" % (col, row.get("rc")))
        recorded = sum(c.get("lanes", 0) for c in row.get("chunks") or [])
        if recorded != row.get("owed"):
            errors.append("%s recorded %s of %s owed lane(s)" % (col, recorded, row.get("owed")))
        for chunk in row.get("chunks") or []:
            if chunk.get("lanes") and not all(r.get("admissible") for r in chunk.get("records") or [{}]):
                errors.append("%s worker %s left an inadmissible record" % (col, chunk.get("worker")))
    if doc.get("ok") is not True and not errors:
        errors.append("the summary is not ok")
    return errors


def record_dirs(root):
    """Every directory under ROOT that holds a column record (<label>/w<i>/ of identity_wheel_record.py)."""
    return sorted({str(p.parent) for p in Path(root).rglob("*.identical.json")})


class IdentityOnWheels:
    """The --identity-on-wheels steps and hooks of tools/release.py's Release (a mixin)."""

    # ------------------------------------------------------------------ the option
    def single(self):
        # read defensively: partial Releases (tests' fakes, a publisher called directly) carry no args; the new
        # behaviour applies only when the option is explicitly on
        return bool(getattr(getattr(self, "args", None), "identity_on_wheels", False))

    # ------------------------------------------------------------------ fail soft (tools/release_verdicts.py)
    def strict(self):
        """--strict: every SOFT check is HARD (the behavior before 2026-11-08). Read defensively like single()."""
        return bool(getattr(getattr(self, "args", None), "strict", False))

    def soft_fail(self, vendor, name, reason, log=None):
        """Record one SOFT failure (soft-failures.json, the SOFT FAIL line, the notice); nothing in a dry run,
        a --status read or a partial Release without a release dir."""
        import release_verdicts as RV
        if getattr(self, "dry", False) or getattr(self, "readonly", False):
            return False
        try:
            rel = self.rel
        except (AttributeError, KeyError, TypeError):
            return False
        # the notice goes to <evidence root>/rel<ver>/ when the state is in its default place
        # (<evidence root>/release/<version>, the evidence root being ~/mojolearn-evidence or
        # MOJOLEARN_EVIDENCE_ROOT); any other state dir (--state-dir, the tests' fakes) keeps it under that dir
        base = getattr(self, "base", None)
        root = None if base is None else (Path(base).parent.parent
                                          if Path(base).name == self.version and Path(base).parent.name == "release"
                                          else Path(base))
        return RV.record(rel, self.version, vendor, name, reason, log=log, say=self.say,
                         evidence_root=root or Path(rel))

    def soft_judge(self, vendor, hard, soft):
        """(errors, soft_names): HARD errors stop the gate; each SOFT (name, reason, log) is recorded and lets it
        pass, unless --strict, which makes it an error again."""
        import release_verdicts as RV
        errors = list(hard)
        names = []
        for name, reason, log in soft:
            if RV.is_soft(name, self.strict()):
                self.soft_fail(vendor, name, reason, log)
                names.append(name)
            else:
                errors.append(reason)
        return errors, names

    def soft_failures(self):
        """Every SOFT failure recorded for this freeze (soft-failures.json), [] when none."""
        import release_verdicts as RV
        try:
            return RV.load(self.rel)
        except (AttributeError, KeyError, TypeError):
            return []

    def rebuild_all(self):
        """--rebuild-all: every family builds and every lane records on every device, every check unit runs."""
        return bool(getattr(getattr(self, "args", None), "rebuild_all", False))

    def reuse(self):
        """FAMILY REUSE IS THE DEFAULT (AGENTS.md part 4, Andrew 2026-11-28): under --identity-on-wheels the one run
        records only the lanes of the families the plan records (lanes_owed, tools/release_families.py), and a check
        unit or runtime unit whose content key (its files and the exact native bytes) matches its newest passing
        record is reused. --rebuild-all turns all of it off. The per-lane selector (identity_columns.py changed-lanes,
        which Andrew 2026-11-05 said cannot be trusted to narrow) decides nothing any more."""
        return self.single() and not self.rebuild_all()

    def nvidia_columns(self):
        text = getattr(self.args, "nvidia_columns", "") or ",".join(DEFAULT_NVIDIA_COLUMNS)
        cols = [c for c in text.split(",") if c]
        if not cols or any(c not in ("nvidia", "ptx") for c in cols) or len(set(cols)) != len(cols):
            raise SystemExit("release: --nvidia-columns is a comma list of nvidia, ptx (got %r)" % text)
        return cols

    def vendor_columns(self, vendor):
        return {"nvidia": self.nvidia_columns(), "amd": ["amd"], "apple": ["apple"], "cpu": ["cpu"]}[vendor]

    def label_device(self, vendor):
        env = os.environ.get("MOJOLEARN_IDENTITY_LABEL_" + vendor.upper(), "")
        if env:
            return env
        if vendor == "apple":
            try:
                brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                       text=True, timeout=10).stdout
            except (OSError, subprocess.SubprocessError):
                brand = ""
            return re.sub(r"[^a-z0-9]", "", brand.lower().replace("apple", "")) or "apple"
        if vendor == "amd":
            # a Hot Aisle box is a 1x MI300X VM (tools/hotaisle_amd.sh refuses any other model; lane
            # hotaisle-restore-1): its labels say so. The device class in the content key stays "amd".
            held = getattr(self, "held_boxes", lambda: {})().get("amd") or {}
            if held.get("provider") == "hotaisle":
                return "mi300x"
        return DEFAULT_LABEL_DEVICE[vendor]

    def identity_dir(self):
        return self.rel / "identity-wheels"

    # ------------------------------------------------------------------ what is owed, before any rental
    def family_lanes(self):
        """(lanes to record, every lane, the family plan) at the frozen source, decided once per process and
        written to identity-wheels/plan/families.json: the plan's families (release_reuse.make_plan ->
        release_families.apply) with the kept families whose columns do not rest on the shipped bytes moved to
        RECORD (release_families.settle, over the frozen source's reference table and records). The lanes and the
        map are the frozen source's (tools/identity_columns.py lanes --scope all; bindings/release_families.json),
        so the Mac and every box map a family to the same lanes. Same lanes on every column."""
        cache = self.__dict__.get("_family_lanes")
        if cache is not None:
            return cache
        import release_families as RF
        src = Path(self.src)
        fam = RF.load(src / "bindings" / "release_families.json", src / "bindings" / "merged_groups.json") \
            if (src / "bindings" / "release_families.json").is_file() else RF.load()
        plan = self.plan()
        lanes = RF.all_lanes(root=src)
        if self.rebuild_all() or not plan.get("families"):
            # --rebuild-all, or a plan with no family decision (a measurement build's): every lane
            record = list(lanes)
        else:
            record = RF.settle(plan, lanes, fam, source_root=src, cache_dir=self.evidence / "release" / "identities")
        work = self.identity_dir() / "plan"
        work.mkdir(parents=True, exist_ok=True)
        write_json(work / "families.json", dict(plan.get("families") or {}, commit=self.commit, lanes=len(lanes),
                                                record=record, recording=RF.recording(plan.get("families"))))
        self._family_lanes = (record, lanes, plan.get("families") or {})
        return self._family_lanes

    def record_families(self, column=None):
        """The --record-families value every recorder gets: `all` under --rebuild-all, else the families that record
        (comma list; `none` when none does). COLUMN (apple, cpu, nvidia, ptx, amd): when stored records of the same
        content already stand for some of its lanes (advance_cover), exactly the lanes still owed (`lane.<name>`
        tokens, release_families.plan_of_tokens; `none` when none is)."""
        if column is not None and not self.dry and self.advance_cover(column)[0]:
            owed = self.lanes_owed(column)
            return ",".join("lane." + lane for lane in sorted(owed)) or "none"
        if self.rebuild_all():
            return "all"
        import release_families as RF
        record, lanes, fplan = self.family_lanes()
        if not fplan:
            return "all"   # no family decision in the plan: every lane records (family_lanes)
        # the families, and with them the changed shared items (`shared.<binding>`, `sharedpy.<token>`) and the
        # lanes the harness owes (`lane.<name>`): RF.record_tokens; a recorder reads them back over the same map
        # (RF.plan_of_tokens), so it selects exactly the lanes family_lanes decided here
        return ",".join(RF.record_tokens(fplan)) or "none"

    def lanes_owed(self, column):
        """[lanes] COLUMN records at this freeze: the lanes of every family that records (family_lanes), the same on
        every column; under --rebuild-all every lane. Static, on this Mac, before any rental."""
        if self.dry:
            # A DRY RUN READS NO RECORDS: the kept-column check walks the build closures of every commit the kept
            # cells rest on (release_families.kept_refusals). The dry plan treats the selection as undecided and
            # prints the commands the real run decides by; --plan prints the family table itself.
            return None
        if column not in ("nvidia", "ptx", "amd", "apple", "cpu"):
            raise KeyError(column)
        record, lanes, _ = self.family_lanes()
        # EVERY CHECK RUNS ONCE PER CONTENT (AGENTS.md part 4, Andrew 2026-12-01): a lane a stored record of the same
        # content already stands for (made in advance, or by an earlier freeze) is not owed (advance_cover)
        taken, _why = self.advance_cover(column)
        done = {lane for _entry, got in taken for lane in got}
        cache = self.__dict__.setdefault("_lanes_owed", {})
        cache[column + ":reused"] = len(lanes) - len(record) + len(done)
        return [lane for lane in record if lane not in done]

    def vendor_lanes(self, vendor):
        """(reused, owed) lane counts of a vendor's columns by the family plan; owed None: undecided (a dry run)."""
        reused, run = 0, 0
        if not self.reuse():
            return 0, "all"   # --rebuild-all: every lane, no family plan decides
        for col in self.vendor_columns(vendor):
            owed = self.lanes_owed(col)
            if owed is None:
                return reused, None
            run += len(owed)
            reused += self.__dict__.get("_lanes_owed", {}).get(col + ":reused", 0)
        return reused, run

    def single_box_owed(self, vendor):
        """Why the vendor's one box job still has work, or None (no rental). The box job is done exactly when its
        gate report for these wheel bytes PASSes with a complete identity summary (gate_ok); that is also the only
        reuse of the device checks (an earlier PASS for the same bytes). Prints REUSED n / RUN m."""
        ok, why = self.gate_ok(vendor)
        reused, run = self.vendor_lanes(vendor)
        plan = self.units_plan(vendor) if not ok else None
        composed = ""
        if self.reuse() and not ok and run == 0 and plan is not None and not plan["owed"] and not self.dry:
            # NOTHING OWED: no lane, no check unit; the runtime report is composed from reused unit receipts on
            # this Mac (release_runtime_installed.py run --reused-only, which launches nothing). If every runtime
            # unit is reused too, the box job's evidence exists without a box: no rental.
            composed = self.compose_without_box(vendor)
            ok, why = self.gate_ok(vendor)
        units = "" if plan is None else ("; units REUSED %d / RUN %d" % (plan["reused"], len(plan["owed"]))
                                         if self.reuse() else "; units RUN all")
        self.say("  %s: REUSED %d / RUN %s lane(s)%s; %s%s" % (
            vendor, reused, "?" if run is None else run, units,
            ("nothing owed, composed on this Mac" if composed == "composed" else "done for these wheel bytes")
            if ok else (composed or "owed on the box"), "; no rental" if ok else ""))
        return None if ok else why

    # ------------------------------------------------------------------ records made in advance (content keys)
    #: column -> the store kind its records are kept under (tools/release_content_key.py): a vendor's columns are
    #: recorded by its one box job, so they are kept (and taken) with that job's results
    ADVANCE_KIND = {"apple": "apple", "cpu": "cpu", "nvidia": "gate-nvidia", "ptx": "gate-nvidia", "amd": "gate-amd"}

    def release_root(self):
        """<evidence>/release, where every release and measurement build keeps what is shared across freezes (the
        check-unit store, the advance-record store); a --state-dir elsewhere (the tests) keeps its own."""
        base = Path(self.base).parent
        ev = Path(getattr(self, "evidence", "") or base)
        return ev / "release" if base in (ev / "release", ev / "release-candidates") else base

    def advance_store(self):
        return self.release_root() / "advance-records"

    def advance_wheels(self, column):
        """[[wheel, ...], ...]: each set of this freeze's wheels the column could have been recorded from. The CPU
        column takes either the Linux core wheel (a GitHub runner, a box) or the macOS wheel (the laptop): the CPU
        bits agree across platforms (AGENTS.md part 2) and the admission compares them with every column."""
        def present(ws):
            return [Path(w) for w in ws] if ws and all(w and Path(w).is_file() for w in ws) else None
        if column == "apple":
            sets = [[self.macos_wheel()]]
        elif column == "cpu":
            sets = [[self.split_final("linux")], [self.macos_wheel()]]
        else:
            try:
                sets = [self.candidate_gate_wheels("nvidia" if column in ("nvidia", "ptx") else "amd")]
            except Exception:   # nothing packed yet
                sets = []
        return [ws for ws in (present(s) for s in sets) if ws]

    def advance_keys(self, column):
        """The content keys of COLUMN over advance_wheels (tools/release_content_key.py column_key), cached per
        wheel file (path, size, mtime): a wheel packed later in the same run is keyed when it exists."""
        import release_content_key as K
        cache = self.__dict__.setdefault("_advance_keys", {})
        keys = []
        kcol = "nvidia" if column == "ptx" else column
        for ws in self.advance_wheels(column):
            stamp = (kcol, tuple((str(w), w.stat().st_size, w.stat().st_mtime_ns) for w in ws))
            if stamp not in cache:
                try:
                    cache[stamp] = K.column_key(kcol, ws, self.commit, ROOT, self.advance_families())
                except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
                    self.say("  advance key of %s not computed (%s): its lanes record" % (column, exc))
                    cache[stamp] = None
            if cache[stamp]:
                keys.append(cache[stamp])
        return keys

    def advance_families(self):
        fam = self.__dict__.get("_advance_fam")
        if fam is None:
            import release_content_key as K
            fam = self._advance_fam = K.load_families(self.commit, ROOT)
        return fam

    def advance_accept(self, column):
        """A store manifest's test beyond the key: a vendor's stored box job recorded the same columns."""
        kind = self.ADVANCE_KIND[column]
        if not kind.startswith("gate-"):
            return None
        want = sorted(self.vendor_columns(kind[len("gate-"):]))
        return lambda m: sorted(m.get("columns") or []) == want

    def advance_cover(self, column):
        """([(store entry, lanes it stands for)], {lane: why still owed}) of COLUMN at this freeze: the family lanes
        (family_lanes) a stored record of the same content key stands for, wherever and whenever it was made.
        Nothing in a dry run (no wheels are read)."""
        if self.dry:
            return [], {}
        cache = self.__dict__.setdefault("_advance_cover", {})
        keys = self.advance_keys(column)
        stamp = (column, tuple(k["digest"] for k in keys))
        if not keys:
            return [], {}   # no wheel of this column yet: nothing to compare, nothing taken
        if stamp not in cache:
            import release_content_key as K
            record, _lanes, _ = self.family_lanes()
            if not record:
                cache[stamp] = ([], {})
            else:
                cache[stamp] = K.cover(self.advance_store(), self.ADVANCE_KIND[column], keys, list(record),
                                       self.advance_families(), accept=self.advance_accept(column))
            taken, why = cache[stamp]
            if taken:
                self.say("  %s: %d lane(s) TAKEN from record(s) of the same content: %s%s" % (
                    column, sum(len(g) for _e, g in taken), ", ".join(
                        "%s (%d lanes, made %s from %s)" % (e["path"].name, len(g), e["manifest"].get("made"),
                                                            e["manifest"].get("origin")) for e, g in taken),
                    ("; %d still owed, e.g. %s: %s" % (len(why), *next(iter(sorted(why.items()))))) if why else ""))
        return cache[stamp]

    def taken_dir(self, column):
        return self.identity_dir() / "taken" / self.ADVANCE_KIND[column]

    def take_records(self, column):
        """The record directories of the entries advance_cover takes for COLUMN, copied under taken/<kind>/ (once:
        an entry already there is kept), so the admission and the in-repo evidence read them with this freeze's own
        records. The newest record of a cell wins at the admission, so a lane recorded again here supersedes it."""
        taken, _ = self.advance_cover(column)
        dest = self.taken_dir(column)
        for entry, _lanes in taken:
            target = dest / entry["path"].name
            if not target.exists():
                tmp = dest / (".tmp-" + entry["path"].name)
                if tmp.exists():
                    shutil.rmtree(tmp)
                shutil.copytree(entry["path"], tmp)
                tmp.rename(target)
        return [dest / e["path"].name for e, _ in taken]

    def deposit_column(self, column, src, wheels, only=None, extra=None, lanes=None, stage=None):
        """Keep what this run recorded for COLUMN in the advance store under the content key of WHEELS, so no later
        freeze or release records it again; the entry path, or None (nothing recorded, or no key). LANES: what SRC
        recorded (default: every lane owed); STAGE: the stage it is (its name and stage key go into the manifest)."""
        import release_content_key as K
        # the cheap refusals first: a dry run, no wheels or no results directory keep nothing, so they never plan the
        # release (lanes_owed reads the family plan, which resolves the run's commit in git)
        if self.dry or not wheels or not Path(src).is_dir():
            return None
        lanes = self.lanes_owed(column) if lanes is None else list(lanes)
        if not lanes:
            return None
        kind = self.ADVANCE_KIND[column]
        kcol = "nvidia" if column == "ptx" else column
        try:
            key = K.column_key(kcol, wheels, self.commit, ROOT, self.advance_families())
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            self.say("  not kept in the advance store (%s)" % exc)
            return None
        extra = dict(extra or {}, version=self.version, source_commit=self.commit)
        if stage is not None:
            fam = self.advance_families()
            extra.update(stage=stage, stage_key=K.stage_digest(key, K.stage_families(fam, lanes)))
        if kind.startswith("gate-"):
            extra["columns"] = self.vendor_columns(kind[len("gate-"):])
        path = K.deposit(self.advance_store(), kind, key, src, lanes, wheels=wheels, origin=src, only=only,
                         extra=extra)
        self.say("  %s: kept %d lane(s) in the advance store: %s" % (column, len(lanes), path))
        return path

    def take_gate(self, vendor, output):
        """A stored box job of VENDOR (kind gate-<vendor>) that passed whole and whose content key stands for every
        lane this freeze owes on the vendor's columns becomes this freeze's gate output (copied into OUTPUT; its
        advance.json says from where): the identity columns, the device-check units, the logical-shard gate, the
        runtime qualifier and the measurement smoke all ran on this content, so none runs again. True when taken."""
        if self.dry or not self.single():
            return False
        record, _lanes, _ = self.family_lanes()
        for column in self.vendor_columns(vendor):
            taken, why = self.advance_cover(column)
            if why or not taken:
                return False
        entries = {e["path"] for c in self.vendor_columns(vendor) for e, _ in self.advance_cover(c)[0]}
        if len(entries) != 1:
            return False   # the lanes come from several jobs: their identity records are taken, the job runs
        entry = next(iter(entries))
        import release_content_key as K
        manifest = K.entries(self.advance_store(), "gate-" + vendor)
        manifest = next((e["manifest"] for e in manifest if e["path"] == entry), {})
        if not manifest.get("gate_ok") or set(manifest.get("lanes") or []) < set(record):
            return False
        output = Path(output)
        if output.exists():
            output.rename(output.with_name(output.name + ".replaced-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")))
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(entry, output)
        self.say("  gate-%s: TAKEN whole from %s (made %s from %s): nothing runs on a box" % (
            vendor, entry, manifest.get("made"), manifest.get("origin")))
        return True

    def deposit_gate(self, vendor, output):
        """After VENDOR's box job passed: its whole results directory kept in the advance store (gate_ok)."""
        if self.dry or not self.single():
            return None
        if (Path(output) / "advance.json").is_file():
            return None   # taken from the store: already there
        try:
            wheels = self.candidate_gate_wheels(vendor)
        except Exception:
            return None
        # the lanes this job recorded: its stages' (each already kept on its own as it came home), else every owed
        staged = [read_json(p) or {} for p in sorted((Path(output) / "identity" / "stages").glob("*/stage.json"))]
        lanes = sorted({l for m in staged for l in m.get("lanes") or []}) or None
        return self.deposit_column(self.vendor_columns(vendor)[0], output, wheels, extra=dict(gate_ok=True),
                                   lanes=lanes)

    def deposit_gate_stages(self, vendor, output, work=None):
        """EVERY FINISHED STAGE OF VENDOR'S BOX JOB KEPT, WHATEVER THE JOB'S EXIT (record-stages-1): each
        out/identity/stages/<family>/ whose stage.json says rc 0, whose summary proves its columns and whose every
        record is complete goes into the advance store (kind gate-<vendor>, gate_ok false: its identity records
        only; the device checks still run). The stages are read from the fetched results; when a planned stage is
        not there (a box that died, a lease that ended before the final upload), from the job's newest R2 snapshot
        (tools/box_persist.py fetch --tag <the job's tag>). Never raises: a stage that cannot be kept stays owed.
        Returns the stages kept."""
        if self.dry or not self.single():
            return []
        kept = []
        try:
            wheels = self.candidate_gate_wheels(vendor)
            cols = self.vendor_columns(vendor)
            planned = [s for s, _t in (read_json(self.identity_dir() / "plan" / ("stages-%s.json" % vendor)) or [])]
            roots = [Path(output) / "identity" / "stages"]
            have = {p.parent.name for p in roots[0].glob("*/stage.json")}
            if planned and not set(planned) <= have:
                roots += self.gate_snapshot_stages(vendor, Path(output), work)
            seen = set()
            for root in roots:
                for meta_path in sorted(Path(root).glob("*/stage.json")):
                    d = meta_path.parent
                    meta = read_json(meta_path) or {}
                    if d.name in seen or meta.get("rc") != 0 or not meta.get("lanes"):
                        continue
                    errors = summary_errors(read_json(d / SUMMARY), cols) + self.stage_records_complete(d)
                    if errors:
                        self.say("  %s stage %s not kept: %s" % (vendor, d.name, "; ".join(errors)[:300]))
                        continue
                    path = self.deposit_column(cols[0], d, wheels, lanes=meta["lanes"], stage=d.name,
                                               extra=dict(gate_ok=False))
                    if path:
                        seen.add(d.name)
                        kept.append(d.name)
                        self.say("  %s stage %s: %d lane(s) kept: %s" % (vendor, d.name, len(meta["lanes"]), path))
        except Exception as exc:   # keeping is best effort; what is not kept stays owed and records again
            self.say("  %s: the finished stages were not all kept (%s)" % (vendor, exc))
        self.advance_refresh()
        return kept

    def gate_snapshot_stages(self, vendor, output, work=None):
        """[dir] holding stages/<family>/ from the job's newest R2 snapshot (its tag from the job --state)."""
        work = Path(work or self.rel / "gates")
        st = read_json(work / ("%s-%s.job.json" % (vendor, output.name))) or {}
        tag = st.get("tag")
        if not tag:
            return []
        dest = work / ("stages-%s" % tag)
        if dest.exists():
            shutil.rmtree(dest)
        rc = self.run([sys.executable, str(ROOT / "tools" / "box_persist.py"), "fetch", "--tag", tag, "--dest",
                       str(dest), "--extract"], None, work / ("stages-%s.log" % tag), cwd=ROOT)
        if rc != 0:
            self.say("  %s: no R2 snapshot of job %s (rc %s)" % (vendor, tag, rc))
            return []
        return sorted({p.parent.parent for p in dest.rglob("identity/stages/*/stage.json")})

    # ------------------------------------------------------------------ composing a vendor's evidence with no box
    def runtime_prior_dir(self, vendor):
        """A staged directory of the newest passing runtime unit receipts of VENDOR's device class, or None."""
        import runtime_qualifier_units as units
        gate = "gate-" + vendor if vendor != "cpu" else "gate-nvidia"
        sources = self.runtime_unit_sources(gate)
        if vendor == "apple":
            sources += [self.apple_runtime_store()] if self.apple_runtime_store().is_dir() else []
        if vendor == "cpu":
            sources += [p for root in self.state_roots()
                        for p in sorted(root.glob("*/*/identity-wheels/cpu/artifacts/cpu-wheel-checks/runtime/units"))]
        dest = self.identity_dir() / ("runtime-prior-compose-%s-%d" % (vendor, os.getpid()))
        staged = units.stage_prior(sources, dest, (vendor,))
        return dest if staged else None

    def matching_python(self, prior):
        """A local interpreter whose cache tag equals the reused receipts' (the reuse rule checks it), or None."""
        tags = {}
        for p in Path(prior).rglob("*.json"):
            tag = (read_json(p) or {}).get("interpreter_cache_tag")
            if tag:
                tags[tag] = tags.get(tag, 0) + 1
        if not tags:
            return None
        want = max(tags, key=tags.get)
        m = re.fullmatch(r"cpython-(\d)(\d+)", want)
        candidates = [sys.executable, self.smoke_python()] + (["python%s.%s" % m.groups()] if m else [])
        for py in candidates:
            try:
                got = subprocess.run([py, "-c", "import sys; print(sys.implementation.cache_tag)"],
                                     capture_output=True, text=True, timeout=60).stdout.strip()
            except (OSError, subprocess.SubprocessError):
                continue
            if got == want:
                return py
        return None

    def compose_runtime(self, vendor, wheels, device, out):
        """True when OUT/runtime-report.json was composed from reused receipts only (nothing launched)."""
        prior = self.runtime_prior_dir(vendor)
        if prior is None:
            return False
        py = self.matching_python(prior)
        if py is None:
            return False
        tmp = Path(str(out) + ".compose-%d" % os.getpid())
        cmd = [sys.executable, "tools/release_runtime_installed.py", "run", "--vendor", vendor, "--source-root",
               str(self.src), "--source-commit", self.commit, "--python", py, "--device-class", device,
               "--prior-units", str(Path(prior) / device), "--reused-only", "--out", str(tmp)]
        for w in wheels:
            cmd += ["--wheel", str(w)]
        with open(self.identity_dir() / ("runtime-compose-%s.log" % vendor), "w") as log:
            rc = subprocess.run(cmd, cwd=str(self.src), stdout=log, stderr=subprocess.STDOUT).returncode
        report = read_json(tmp / "runtime-report.json") or {}
        if rc != 0 or report.get("status") != "passed":
            return False
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        if Path(out).exists():
            Path(out).rename(Path(str(out) + ".replaced-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")))
        tmp.rename(out)
        return True

    def compose_without_box(self, vendor):
        """'composed' when the vendor's identity summary, unit summary and runtime report were all written from
        reused evidence on this Mac (nothing owed anywhere), else why not."""
        import release_check_units as U
        plan = self.units_plan(vendor)
        output = self.gate_out(vendor)
        if not self.compose_runtime(vendor, self.candidate_gate_wheels(vendor), self.device_class(vendor),
                                    output / ("runtime-" + vendor)):
            return "runtime units owed (or no reusable receipts on this Mac): the box job runs them"
        cols = {c: dict(label=c, owed=0, reused=self.__dict__.get("_lanes_owed", {}).get(c + ":reused"), chunks=[], rc=0)
                for c in self.vendor_columns(vendor)}
        write_json(output / "identity" / SUMMARY, dict(schema="mojolearn.identity-wheels.v1", ok=True, columns=cols,
                                                       composed="nothing owed: every lane reused"))
        U.compose_reused(plan, output / "units", self.commit)
        return "composed"


    # ------------------------------------------------------------------ the device checks as units
    def unit_store(self):
        """One store of device-check unit records for every release and measurement build (release_root): a unit
        recorded on a measurement build's wheels is reused by the release whose wheels have the same unit key."""
        return self.release_root() / "check-units"

    def state_roots(self):
        """Every directory of release and measurement-build states whose retained receipts a reuse may read."""
        roots = [Path(self.base).parent, self.release_root(), self.release_root().parent / "release-candidates"]
        return [r for i, r in enumerate(roots) if r not in roots[:i]]

    def device_class(self, vendor):
        return {"nvidia": "nvidia-sm_89", "amd": "amd-gfx942", "cpu": "cpu-linux-x86_64"}.get(
            vendor) or self.apple_device_class()

    def units_plan_path(self, vendor):
        return self.identity_dir() / ("units-%s.json" % vendor)

    def units_plan(self, vendor):
        """tools/release_check_units.py plan for VENDOR's wheels at the frozen source (static, on this Mac): which
        device-check units are owed and which reuse an earlier record of the same key. None: undecidable."""
        cache = self.__dict__.setdefault("_units_plan", {})
        if vendor in cache:
            return cache[vendor]
        if self.dry:
            # a dry run has no wheels and no frozen source tree to plan units over (its cwd does not exist yet:
            # the --identity-on-wheels dry run raised FileNotFoundError here); the step only says what it would run
            return None
        # the CPU column installs the core wheel alone (no cpu split package: SPLIT_PACKAGES has none, and
        # candidate_gate_wheels("cpu") raised KeyError at identity-cpu in 0.8.66 run e, 2026-11-07)
        wheels = ([self.macos_wheel()] if vendor == "apple" else [Path(self.split_final("linux"))] if vendor == "cpu"
                  else self.candidate_gate_wheels(vendor))
        out = self.units_plan_path(vendor)
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "tools/release_check_units.py", "plan", "--vendor", vendor,
               "--device-class", self.device_class(vendor), "--source-root", str(self.src),
               "--store", str(self.unit_store()), "--json", str(out)] + ([] if self.reuse() else ["--rebuild-all"])
        for w in wheels:
            cmd += ["--wheel", str(w)]
        with open(self.identity_dir() / ("units-%s.log" % vendor), "w") as log:
            rc = subprocess.run(cmd, cwd=str(self.src), stdout=log, stderr=subprocess.STDOUT).returncode
        cache[vendor] = read_json(out) if rc == 0 else None
        return cache[vendor]

    def keep_unit_records(self, root):
        """Every unit record a run brought home (<root>/records/<class>/<unit>/<key12>.json) into the store."""
        import shutil
        kept = 0
        for p in sorted(Path(root).glob("records/*/*/*.json")):
            dest = self.unit_store() / p.relative_to(Path(root) / "records")
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dest)
                kept += 1
        return kept

    # ------------------------------------------------------------------ the box job
    def gate_identity_args(self, vendor):
        if not self.single():
            return []
        args = ["--identity-columns", ",".join(self.vendor_columns(vendor)), "--label-device", self.label_device(vendor)]
        # the families whose lanes record (tools/release_families.py); a dry run decides no family (lanes_owed) and
        # shows the widest value, `all`; the real run passes the plan's
        args += ["--record-families", self.record_families(self.vendor_columns(vendor)[0]) if not self.dry else "all"]
        if self.rebuild_all():
            args.append("--rebuild-all")
        if not self.dry and self.units_plan(vendor) is not None:
            args += ["--units-plan", str(self.units_plan_path(vendor))]
        # IN STAGES (record-stages-1): the owed lanes of the vendor's columns cut by family, smallest first; the box
        # job records one stage at a time and sends each finished one home at once (release_gate_job.sh)
        stages = self.box_stages(vendor)
        if stages:
            path = self.identity_dir() / "plan" / ("stages-%s.json" % vendor)
            write_json(path, [[s, ",".join("lane." + l for l in sorted(lanes))] for s, lanes in stages])
            args += ["--record-stages-file", str(path)]
        return args

    def box_stages(self, vendor):
        """[(stage, [lanes])] the vendor's box job records (the union of its columns' owed lanes), or []."""
        if self.dry:
            return []
        import release_content_key as K
        owed = sorted({lane for c in self.vendor_columns(vendor) for lane in (self.lanes_owed(c) or [])})
        chosen = self.chosen_stages()
        return [(s, l) for s, l in (K.stages(self.advance_families(), owed) if owed else [])
                if chosen is None or s in chosen]

    def single_gate_ok(self, vendor, output, measure=None):
        """(ok, why) of the one box job under --identity-on-wheels: the identity summary of its columns, every owed
        device-check unit passed (the rest reused), and the installed-runtime qualifier's report. MEASURE: judge the
        measurement smoke's summary here too; None (default) = only under --strict (otherwise the smoke arrives after
        the verdict and tools/release.py judge_measure_smoke records it)."""
        if measure is None:
            measure = self.strict()
        import release_check_units as U
        output = Path(output)
        # HARD (identity, install-load, shardcheck) stop the gate; SOFT (autograd/*, adapters, the measurement
        # smoke, the runtime qualifier) are recorded and notified (tools/release_verdicts.py CHECK_CLASS)
        errors = ["identity: " + e for e in summary_errors(read_json(output / "identity" / SUMMARY),
                                                           self.vendor_columns(vendor))]
        soft = []
        plan = read_json(self.units_plan_path(vendor))
        for e in U.summary_errors(read_json(output / "units" / U.SUMMARY), plan):
            m = re.fullmatch(r"unit (\S+) did not pass", e)
            if m:
                soft.append((m.group(1), "units: " + e, output / "units"))
            else:
                errors.append("units: " + e)
        # THE ONE-GPU MULTI-DEVICE GATE, UNCONDITIONAL (Andrew 2026-11-06): every box job runs
        # tools/logical_shard_identity.py on these wheel bytes whatever changed; no reuse or selector waives it.
        import logical_shard_identity as LS
        errors += ["shardcheck: " + e for e in LS.summary_errors(read_json(Path(output) / "shardcheck" / LS.SUMMARY))]
        # THE MEASUREMENT SMOKE, UNCONDITIONAL (Andrew 2026-11-06): every box job runs every measurement recipe once at
        # its smoke shape, ours only, on these wheel bytes (tools/release_measurement_smoke.py); nothing waives it.
        # It runs LAST in the one gate job (2026-11-08) and its summary comes home after the HARD parts: judged here
        # only under --strict (measure); otherwise tools/release.py judge_measure_smoke records it when it lands.
        smoke = measure_smoke_errors(output) if measure else []
        if smoke:
            soft.append(("measuresmoke", "; ".join(smoke), measure_smoke_summary(output)))
        runtime, cases = self.gate_runtime_error(vendor, output)
        if runtime:
            soft.append(("runtime", runtime, output / ("runtime-" + vendor) / "runtime-report.json"))
        errors, softened = self.soft_judge(vendor, errors, soft)
        if errors:
            return False, "; ".join(errors)
        self.keep_unit_records(output / "units")
        return True, ("PASS: identity recorded once from these wheels; device-check units passed or reused; "
                      "logical-shard gate MATCH; measurement smoke %s; %s runtime cases%s"
                      % ("SOFT FAIL" if "measuresmoke" in softened else measure_smoke_note(output) if measure
                         else "judged when it lands", cases,
                         ("; SOFT FAIL (fix lanes owed): " + ", ".join(softened)) if softened else ""))

    def gate_identity_errors(self, vendor, output, correctness):
        """Under --identity-on-wheels: the box job's column record must be complete (or nothing owed) and its gate
        must have dropped the identity-lane jobs; without it the gate must have run them."""
        once = (correctness or {}).get("identity_lanes") == "recorded-once"
        if not self.single():
            return ["the gate dropped its identity-lane jobs, but this release did not record identity on the wheels"] \
                if once else []
        if not once:
            return ["--identity-on-wheels: the gate ran its identity-lane jobs again (no --no-identity-lanes)"]
        doc = read_json(Path(output) / "identity" / SUMMARY)
        return ["identity: " + e for e in summary_errors(doc, self.vendor_columns(vendor))]

    def apple_workers(self):
        """`--workers-per-gpu N` when MOJOLEARN_APPLE_RECORD_WORKERS names a count, else nothing (the recorder's own
        plan). 2026-12-01: the plan held the laptop to ONE worker on a November figure of 10 GB a worker (growth
        since fixed); the worker measured 0.55 GB, and one worker needs about five hours for the 1107 lanes with
        every fixture. The orchestrator names the count until a finished record prints the peak for PEAKS."""
        n = (os.environ.get("MOJOLEARN_APPLE_RECORD_WORKERS") or "").strip()
        if not n:
            return []
        if not n.isdigit() or not 1 <= int(n) <= 4:
            raise SystemExit("MOJOLEARN_APPLE_RECORD_WORKERS must be 1..4, not %r" % n)
        return ["--workers-per-gpu", n]

    def source_recorder(self):
        """THE RECORDER OF THE WHEEL'S OWN SOURCE: <source checkout>/tools/identity_wheel_record.py. The recorder,
        record_identity_column.sh and the harness it runs are the SOURCE commit's, as on every other path (the box job
        runs them in the clean tree at the source commit, tools/ops/release_gate_job.sh; the GitHub CPU job checks out
        inputs.source_commit): record_identity_column.sh takes its tree commit from its own location
        (tools/ops/tree_commit.sh) and refuses an installed wheel whose identity_columns/COMMIT names another, and that
        commit is the record's witness at the admission (tools/admit_identity_columns.sh, identity_code_equal.py).
        Run from the tooling checkout, a measurement build's record (wheel at its commit, tooling at main) refused
        "installed wheel source f2929bd12ddd, harness tree 0785a41a2ec5" (2026-12-01). The harness bytes are in the
        content key (release_content_key.HARNESS_PATHS) at the same source commit."""
        return str(Path(self.src) / "tools" / "identity_wheel_record.py")

    # ------------------------------------------------------------------ STAGES: one recorder run per family
    # Andrew 2026-12-01, after a full disk killed the Apple record 2 h 45 min in and all of it was lost ("why can't the
    # apple be done in stages? keep progress from being lost?"). The Mac's columns (gate-apple; identity-cpu
    # --cpu-on laptop) run the SOURCE recorder (source_recorder) ONCE PER STAGE: a stage is a release family
    # (release_content_key.stage_of: a lane's family; a lane of several families the first of them in the map's
    # order; unknown loads or unmapped: `shared`), so every owed lane is in exactly one stage. Smallest first, each
    # into <identity-wheels>/<column>-stages/<stage>/ with `--record-families lane.<a>,lane.<b>,...` (the recorder's
    # own selection: exactly those lanes). A stage that finishes cleanly is kept in the advance store AT ONCE under
    # the content key (stage, stage_key in its manifest) and its directory goes; a rerun takes every kept stage whose
    # content is unchanged (advance_cover, per lane) and runs only what is still owed. An interrupted stage loses only
    # itself, and not even its finished cells: its directory stays, and the rerun resumes it (stage_resume).
    #
    # WHAT THE RECORDER GUARANTEES ABOUT A PARTIAL RECORD (tools/identity_break.py atomic_json, resume_signature;
    # tools/record_identity_column.sh): each chunk's record <label>.lanes-<hash of its lanes>.identical.json is
    # rewritten whole after every finished cell through a temporary file, fsync and os.replace, so an interrupted
    # file is the last finished checkpoint, never torn; it says `complete: false` until the chunk ends, and a
    # complete:false record is refused by the admission ("credits nothing"). The recorder RESUMES a chunk whose
    # record exists at the same commit (`--resume`: completed cells kept, the rest run) only when its resume
    # signature is equal: the same installed files at the same resolved paths, options and MOJO*/thread
    # environment. So a stage reruns with the same venv path (--venv <identity-wheels>/<column>-stages/.venv), the
    # same lanes and the same worker count (stage.json: the chunks, and with them the record names, are a function
    # of the lanes and the workers). A stage whose lanes changed starts fresh (its old directory is set aside); a
    # refused resume sets the stage aside and says so. Only a stage whose every record is complete is kept.
    STAGE_SCHEMA = "mojolearn.record-stage.v1"
    #: THE FREE-DISK FLOOR BEFORE A STAGE STARTS (GiB; MOJOLEARN_RECORD_DISK_FLOOR_GIB overrides). Measured on the
    #: laptop 2026-12-01 (0.9.1.dev0+f2929bd12ddd): the recorder's venv of the macOS wheel 0.56 GiB; the Apple
    #: column's record at 586 of 1107 lanes 12 MB (a whole column about 25 MB), written three times (the stage
    #: directory, the source checkout's retained copy, the advance store) and once more when taken: under 0.7 GiB
    #: a stage. The record that died on `[Errno 28] No space left on device` wrote 12 MB itself; the disk was
    #: filled around it. The floor is that 0.7 GiB plus 4 GiB for the other work on the laptop while a stage runs.
    STAGE_DISK_FLOOR_GIB = 5.0

    def chosen_stages(self):
        """--families a,b: the stages this run records (the rest stay owed and are named); None: every stage."""
        want = (getattr(getattr(self, "args", None), "families", "") or "").strip()
        if not want:
            return None
        names = [f for f in want.split(",") if f]
        known = set(self.advance_families().names())
        unknown = [f for f in names if f not in known]
        if unknown:
            raise SystemExit("--families names unknown famil(y/ies) %s (bindings/release_families.json: %s)"
                             % (", ".join(unknown), ", ".join(sorted(known))))
        return set(names)

    def advance_refresh(self):
        """Forget the cached cover and owed lanes (a stage was just kept in the store)."""
        for k in ("_advance_cover", "_lanes_owed"):
            self.__dict__.pop(k, None)

    def record_stages(self, column):
        """[(stage, [lanes])] of COLUMN's owed lanes (lanes_owed), smallest first (release_content_key.stages)."""
        import release_content_key as K
        return K.stages(self.advance_families(), self.lanes_owed(column) or [])

    def owed_stage_line(self, column):
        """"owed: apple: trees (12 lanes), neural (300 lanes)", or "" when every lane is taken."""
        owed = self.record_stages(column)
        return ("owed: %s: %s" % (column, ", ".join("%s (%d lane%s)" % (s, len(l), "" if len(l) == 1 else "s")
                                                     for s, l in owed))) if owed else ""

    def stage_root(self, column):
        return self.identity_dir() / ("%s-stages" % column)

    def disk_floor_gib(self):
        v = (os.environ.get("MOJOLEARN_RECORD_DISK_FLOOR_GIB") or "").strip()
        try:
            return float(v) if v else self.STAGE_DISK_FLOOR_GIB
        except ValueError:
            raise SystemExit("MOJOLEARN_RECORD_DISK_FLOOR_GIB must be a number of GiB, not %r" % v)

    def free_gib(self, path):
        p = Path(path)
        while not p.exists() and p != p.parent:
            p = p.parent
        return shutil.disk_usage(str(p)).free / float(1 << 30)

    def stage_disk_check(self, column, stage, where):
        """Print the free space; refuse to start the stage below the floor (StepFailed, nothing started)."""
        free, floor = self.free_gib(where), self.disk_floor_gib()
        self.say("  %s stage %s: %.1f GiB free on %s (floor %.1f GiB)" % (column, stage, free, where, floor))
        if free < floor:
            raise StepFailed("%s stage %s not started: %.1f GiB free on %s, below the floor of %.1f GiB (a stage "
                             "writes under 0.7 GiB: its venv and records; MOJOLEARN_RECORD_DISK_FLOOR_GIB); free "
                             "space and rerun: every finished stage is kept" % (column, stage, free, where, floor))

    #: K chunks per record worker, each its own fresh harness process (identity_wheel_record.py, round 17: the laptop's
    #: one-worker Apple neural stage corrupted its own process after ~290 lanes). The SOURCE recorder reads it from
    #: its environment; a stage records the K it started with (stage.json chunks_per_worker) and resumes with it.
    CHUNKS_ENV = "MOJOLEARN_RECORD_CHUNKS_PER_WORKER"

    def record_chunks_per_worker(self):
        """K from MOJOLEARN_RECORD_CHUNKS_PER_WORKER (a positive integer), 1 when unset."""
        k = (os.environ.get(self.CHUNKS_ENV) or "").strip()
        if not k:
            return 1
        if not k.isdigit() or int(k) < 1:
            raise SystemExit("%s must be a positive integer, not %r" % (self.CHUNKS_ENV, k))
        return int(k)

    def stage_chunks(self, out):
        """The K a stage directory was started with (stage.json), else this run's K (a stage of older tooling)."""
        k = (read_json(Path(out) / "stage.json") or {}).get("chunks_per_worker")
        return k if isinstance(k, int) and k >= 1 else self.record_chunks_per_worker()

    def stage_resume(self, out, lanes, wheel_sha):
        """The worker count to pass so an interrupted stage resumes its chunks, or None (a fresh stage). A stage
        directory recorded for other lanes or another wheel is set aside (.stale-<stamp>) and the stage starts
        fresh; a stage directory without stage.json (not made by a stage run) likewise.

        The count the stage was started with (stage.json workers) when it named one; else the recorder chose it,
        and its chunk directories w<i> tell it: the recorder deals K chunks to each worker (CHUNKS_ENV), so the
        chunks over K. (box-parallel, 2026-12-02: before, the chunk count itself was passed back as the worker count,
        so a K=4 one-worker Apple stage resumed with 4 workers and 16 chunks: other record names, every finished
        cell lost and four times the laptop's one worker.)"""
        meta = read_json(Path(out) / "stage.json") if Path(out).is_dir() else None
        if Path(out).exists() and (not meta or meta.get("lanes") != list(lanes) or meta.get("wheel_sha256") != wheel_sha):
            Path(out).rename(Path(out).with_name(Path(out).name + ".stale-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")))
            return None
        if not meta:
            return None
        if meta.get("workers"):
            return int(meta["workers"])
        chunks = [int(p.name[1:]) for p in Path(out).glob("*/w*") if p.is_dir() and p.name[1:].isdigit()]
        return -(-(max(chunks) + 1) // self.stage_chunks(out)) if chunks else None

    def stage_records_complete(self, out):
        """[problems] of a finished stage's record files: every *.identical.json readable and `complete: true`."""
        bad = []
        files = sorted(Path(out).rglob("*.identical.json"))
        for f in files:
            if "evidence" in f.relative_to(out).parts:
                continue
            doc = read_json(f)
            if not isinstance(doc, dict) or doc.get("complete") is not True:
                bad.append("%s is %s" % (f.name, "unreadable" if not isinstance(doc, dict) else "complete:false"))
        return bad if files else ["no record file"]

    def name_stage_evidence(self, out, column, stage):
        """The record's evidence part (evidence/<column>/record/, tools/verification_evidence.py) renamed
        record-<stage>, so the stages' parts sit side by side in verification/latest/<column>/ instead of the last
        one replacing the others."""
        part = Path(out) / "evidence" / column / "record"
        manifest = part / "MANIFEST.json"
        doc = read_json(manifest)
        if not doc:
            return
        doc["part"] = "record-" + stage
        write_json(manifest, doc)
        part.rename(part.with_name("record-" + stage))

    def recorder_supports(self, flag):
        """True when the SOURCE recorder (source_recorder) accepts FLAG: the 0.9.0 recorder (f2929bd12ddd) has
        neither --extended nor --reuse-venv, so its stages each capture the extended references (the admission
        takes agreeing captures of one column) and install their own venv at the same path."""
        try:
            return ('"%s"' % flag) in Path(self.source_recorder()).read_text()
        except OSError:
            return False

    def staged_record(self, column, wheel, argv_of, what):
        """Record COLUMN from WHEEL in stages (the section's comment). ARGV_OF(out, tokens, workers, venv) is the
        recorder command of one stage. Returns the column's line; StepFailed while any stage is owed (failed, not
        started, or not chosen by --families), naming the stages."""
        import release_content_key as K
        stages = self.record_stages(column)
        chosen = self.chosen_stages()
        run = [(s, l) for s, l in stages if chosen is None or s in chosen]
        root = self.stage_root(column)
        venv = root / ".venv"
        wsha = sha256(wheel)
        self.say("  %s: %d lane(s) owed in %d stage(s), smallest first: %s; this run: %s" % (
            column, sum(len(l) for _s, l in stages), len(stages),
            ", ".join("%s %d" % (s, len(l)) for s, l in stages) or "none",
            ", ".join(s for s, _l in run) or "none"))
        failed, kept = [], []
        try:
            for stage, lanes in run:
                out = root / stage
                try:
                    self.stage_disk_check(column, stage, root)
                except StepFailed as exc:
                    failed.append("%s (%s)" % (stage, exc))
                    break   # the disk is short for every later stage too
                workers = self.stage_resume(out, lanes, wsha)
                resumed = (out / "stage.json").is_file()
                out.mkdir(parents=True, exist_ok=True)
                if not resumed:
                    workers = int(self.apple_workers()[1]) if column == "apple" and self.apple_workers() else None
                    write_json(out / "stage.json", dict(schema=self.STAGE_SCHEMA, column=column, stage=stage,
                                                        lanes=list(lanes), wheel_sha256=wsha, workers=workers,
                                                        chunks_per_worker=self.record_chunks_per_worker(),
                                                        started=dt.datetime.now(dt.timezone.utc).isoformat()))
                # the K the stage started with, passed to the source recorder explicitly (a resume deals the same
                # chunks, so the same record names, whatever this shell's variable says)
                chunks = self.stage_chunks(out)
                if chunks > 1 and not self.recorder_supports(self.CHUNKS_ENV):
                    raise StepFailed("%s=%d asked, but the source recorder %s predates it: its stages would run every "
                                     "lane of a worker in one process; unset it or record from a source commit that "
                                     "has it" % (self.CHUNKS_ENV, chunks, self.source_recorder()))
                if resumed:
                    self.say("  %s stage %s: RESUMED with %s worker(s), %d chunk(s) a worker (its finished cells are "
                             "kept)" % (column, stage, workers if workers else "the recorder's", chunks))
                tokens = ",".join("lane." + lane for lane in sorted(lanes))
                log = self.rel / ("%s-stage-%s.log" % ("gate-apple-identity" if column == "apple"
                                                       else "identity-%s-laptop" % column, stage))
                # the source recorder's stage flags, when it has them (from the source commit after 0.9.0): the
                # extended references captured in this run's first stage only, one venv for every stage
                extra = (["--extended", "no"] if stage != run[0][0] and self.recorder_supports("--extended") else []) \
                    + (["--reuse-venv"] if self.recorder_supports("--reuse-venv") else [])
                try:
                    self.must(argv_of(out, tokens, workers, venv) + extra, env={self.CHUNKS_ENV: str(chunks)},
                              log=log, what="%s, stage %s (%d lanes)" % (what, stage, len(lanes)), cwd=self.src)
                except StepFailed as exc:
                    refused = [p for p in out.rglob("*.log") if "REFUSING TO RESUME" in p.read_text(errors="replace")]
                    if refused:
                        out.rename(out.with_name(out.name + ".refused-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")))
                        exc = StepFailed("%s (the recorder refused to resume it: %s; set aside, the rerun records "
                                         "the stage fresh)" % (exc, refused[0]))
                    failed.append("%s (%s)" % (stage, exc))
                    self.say("  %s stage %s FAILED, kept for a resume: %s" % (column, stage, exc))
                    continue
                errors = summary_errors(read_json(out / SUMMARY), [column]) + self.stage_records_complete(out)
                if errors:
                    failed.append("%s (%s)" % (stage, "; ".join(errors)))
                    self.say("  %s stage %s did not record: %s" % (column, stage, "; ".join(errors)))
                    continue
                self.name_stage_evidence(out, column, stage)
                path = self.deposit_column(column, out, [Path(wheel)], lanes=lanes, stage=stage)
                if path is None:
                    failed.append("%s (not kept in the advance store)" % stage)
                    continue
                shutil.rmtree(out)
                kept.append(stage)
                self.advance_refresh()
                self.say("  %s stage %s: %d lane(s) recorded and kept: %s" % (column, stage, len(lanes), path))
        finally:
            shutil.rmtree(venv, ignore_errors=True)
        self.advance_refresh()
        taken = self.take_records(column)
        owed = self.owed_stage_line(column)
        if failed or owed:
            raise StepFailed("; ".join(x for x in (
                ("stage(s) failed: " + "; ".join(failed)) if failed else "",
                owed + (" (not chosen by --families)" if chosen is not None and not failed else ""),
                ("kept: " + ", ".join(kept)) if kept else "") if x) +
                ": every kept stage is taken by a rerun, which records only what is owed")
        return "%s column: the union of %d stored record(s), every lane in exactly one%s" % (
            column, len(taken), ("; recorded now: " + ", ".join(kept)) if kept else "")

    # ------------------------------------------------------------------ Apple: the column, in gate-apple
    def apple_identity_out(self):
        return self.identity_dir() / "apple"

    def apple_identity_ok(self):
        errors = summary_errors(read_json(self.apple_identity_out() / SUMMARY), ["apple"])
        return (not errors), ("Apple column recorded from the macOS wheel" if not errors else "; ".join(errors))

    def apple_identity_gate(self):
        if not self.single():
            return None
        ok, why = self.apple_identity_ok()
        if ok:
            return why + " (summary exists)"
        taken = self.take_records("apple") if not self.dry else []
        if not self.dry and self.lanes_owed("apple") == []:
            return ("Apple column: TAKEN from %d record(s) of the same content, RUN 0" % len(taken) if taken
                    else "Apple column: REUSED, RUN 0 (no family records its lanes)")
        w = self.macos_wheel()
        if not w and not self.dry:
            raise StepFailed("no macOS wheel; run macos-build")
        self.refuse_device_lanes_after_publish("gate-apple")
        name = Path(w).name if w else "<macos wheel>"
        digest = sha256(w) if w and not self.dry else "DRY-RUN"

        def argv(out, families, workers, venv=None):
            return ([sys.executable, str(ROOT / "tools" / "mac_slot.py"), "--wait-timeout", "3600", "metal", "--",
                     sys.executable, self.source_recorder(), "--columns", "apple",
                     "--label-device", self.label_device("apple"), "--wheel", str(w or name),
                     "--sha256", "%s=%s" % (name, digest), "--out", str(out),
                     "--python", self.smoke_python() if not self.dry else "python3.12", "--record-families", families]
                    + (["--workers-per-gpu", str(workers)] if workers else [])
                    + (["--venv", str(venv)] if venv else []))
        if self.dry:
            # A DRY RUN DECIDES NO LANE (lanes_owed): the real run records one stage per family, smallest first
            self.say("  gate-apple: the Apple column records in stages, one recorder run per family (%s)"
                     % self.stage_root("apple"))
            workers = self.apple_workers()
            self.must(argv(self.stage_root("apple") / "<family>", "lane.<the family's owed lanes>",
                           workers[1] if workers else None, self.stage_root("apple") / ".venv"),
                      log=self.rel / "gate-apple-identity.log", what="the Apple column from the macOS wheel",
                      cwd=self.src)
            return None
        line = self.staged_record("apple", w, argv, "the Apple column from the macOS wheel")
        return line + ("; %d record(s) taken before this run" % len(taken) if taken else "")

    # ------------------------------------------------------------------ Apple: adapters and runtime-apple as units
    def apple_adapter_plan(self):
        """The units plan of the macOS wheel, restricted to the adapter unit (what gate-apple runs)."""
        plan = self.units_plan("apple")
        if plan is None:
            return None
        rows = [r for r in plan["units"] if r["unit"] == "adapters"]
        return dict(plan, units=rows, owed=[r["unit"] for r in rows if r["decision"] == "run"],
                    reused=sum(r["decision"] == "reuse" for r in rows))

    def apple_adapter_unit_ok(self):
        plan = self.apple_adapter_plan()
        return bool(plan) and not plan["owed"]

    def apple_adapter_unit_gate(self):
        """The Apple adapter smoke only when its unit is owed; a PASS writes the unit's record."""
        import release_check_units as U
        plan = self.apple_adapter_plan()
        if plan is not None and not plan["owed"]:
            return "adapters REUSED (unit record of the same key on %s)" % plan["device_class"]
        result = self.apple_adapter_gate()
        if plan is not None and not self.dry and self.apple_adapters_ok()[0]:
            U.record_passed(self.unit_store(), plan, "adapters", self.commit,
                            dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        return result

    def apple_runtime_reused(self):
        """runtime-apple composed from reused receipts without the Metal lock (nothing launched), or None.
        Not under --rebuild-all, which runs every unit."""
        if self.dry or not self.reuse() or self.apple_runtime_ok()[0]:
            return None
        w = self.macos_wheel()
        if not w:
            return None
        if self.compose_runtime("apple", [w], self.apple_device_class(), self.apple_runtime_out()):
            ok, why = self.apple_runtime_ok()
            if ok:
                return "runtime-apple REUSED (every unit's receipt; nothing ran): " + why
        return None

    # ------------------------------------------------------------------ CPU on GitHub
    def cpu_out(self):
        return self.identity_dir() / "cpu"

    def cpu_ok(self):
        out = self.cpu_out()
        reused = read_json(out / "reused.json") or {}
        core = self.split_final("linux")
        if (self.reuse() and reused.get("source_commit") == self.commit and core and reused.get("wheel_sha256") == sha256(core)
                and (read_json(out / "runtime-cpu" / "runtime-report.json") or {}).get("status") == "passed"):
            return True, "cpu: REUSED %s lane(s) / RUN 0, units REUSED %s / RUN 0, runtime composed; no dispatch" % (
                reused.get("lanes_reused"), reused.get("units_reused"))
        import release_verdicts as RV
        doc = read_json(out / "run.json") or {}
        # a run that concluded "failure" is judged by its artifacts unless --strict: install, correctness and the
        # column shards are HARD; the runtime, autograd and adapter groups SOFT (tools/release_verdicts.py)
        if doc.get("source_commit") != self.commit or doc.get("conclusion") not in (
                ("success",) if self.strict() else ("success", "failure")):
            return False, "no successful %s run for %s" % (CPU_WORKFLOW, self.commit[:12])
        core = self.split_final("linux")
        if not core or doc.get("wheel_sha256") != sha256(core):
            return False, "the CPU run checked another core wheel"
        checks_path = out / "artifacts" / "cpu-wheel-checks" / "checks.json"
        checks = read_json(checks_path) or {}
        groups = checks.get("checks") or {}
        bad = [k for k, v in groups.items() if v != 0]
        if not groups or "install" not in groups:
            return False, "CPU checks failed or missing: %s" % (", ".join(bad) or "no checks.json")
        hard = ["cpu %s rc %s" % (k, groups[k]) for k in bad if not RV.is_soft("cpu/" + k, self.strict())]
        for part in doc.get("parts") or [str(i) for i in range(doc.get("shards", 0))]:
            errors = summary_errors(read_json(out / "artifacts" / ("cpu-wheel-identity-%s" % part) / SUMMARY), ["cpu"])
            if errors:
                hard.append("cpu column part %s: %s" % (part, "; ".join(errors)))
        if hard:
            return False, "CPU checks failed: " + "; ".join(hard)
        soft = [k for k in bad if RV.is_soft("cpu/" + k, self.strict())]
        for k in soft:
            self.soft_fail("cpu", "cpu/" + k, "CPU check group %s exited %s (run %s)" % (k, groups[k], doc.get("run_id")),
                           out / "artifacts" / "cpu-wheel-checks" / k / "log.txt")
        if doc.get("conclusion") != "success":
            self.soft_fail("cpu", "cpu/job-exit", "%s run %s concluded %s; its HARD parts passed" % (
                CPU_WORKFLOW, doc.get("run_id"), doc.get("conclusion")), checks_path)
        self._cpu_soft_groups = set(soft)
        return True, "cpu column and CPU checks PASSED on GitHub (run %s)%s" % (
            doc.get("run_id"), ("; SOFT FAIL (fix lanes owed): " + ", ".join(soft)) if soft else "")

    def step_identity_cpu(self):
        """IDENTITY-CPU (--identity-on-wheels): the cpu column and every CPU check, once, on GitHub's free runners
        from the built core wheel; the release waits for the run and fetches its artifacts."""
        if not self.single():
            return "skipped (no --identity-on-wheels: the cpu column is recorded by the reference refresh)"
        self.refuse_device_lanes_after_publish("identity-cpu")
        ok, why = self.cpu_ok()
        if ok:
            return why + " (run exists)"
        if self.cpu_on() == "laptop":
            return self.cpu_laptop_record()
        core = self.split_final("linux")
        if not core and not self.dry:
            raise StepFailed("no core wheel; run linux-pack")
        out = self.cpu_out()
        # the cpu records of the same content already made (on the laptop, a runner or an earlier freeze): taken
        taken = self.take_records("cpu") if not self.dry else []
        # THE UNIT RULE ON THE CPU COLUMN: nothing owed (no cpu lane, no cpu unit, every runtime-cpu unit reused)
        # -> no dispatch at all; otherwise the run carries only the owed check groups
        lanes = self.lanes_owed("cpu") if not self.dry and self.reuse() else None
        plan = self.units_plan("cpu") if core and not self.dry else None
        if (self.reuse() and not self.dry and lanes == [] and plan is not None and not plan["owed"]
                and self.compose_runtime("cpu", [core], self.device_class("cpu"), out / "runtime-cpu")):
            write_json(out / "reused.json", dict(source_commit=self.commit, wheel_sha256=sha256(core),
                                                 lanes_reused=self.__dict__.get("_lanes_owed", {}).get("cpu:reused"),
                                                 units_reused=plan["reused"]))
            ok, why = self.cpu_ok()
            if ok:
                return why
        owed = (plan or {}).get("owed") or []
        groups = (sorted({"correctness" if u == "install-load" else "adapters" if u == "adapters" else "autograd"
                          for u in owed} | {"runtime"}) if plan is not None
                  else ["adapters", "autograd", "correctness", "runtime"])   # no plan: every group runs
        entries = ",".join(u.split("/", 1)[1] for u in owed if u.startswith("autograd/"))
        if plan is not None and not self.reuse():
            self.say("  cpu: RUN all lanes, all units (%s; --rebuild-all)" % ",".join(groups))
        elif plan is not None:
            self.say("  cpu: REUSED %s / RUN %s lane(s); units REUSED %d / RUN %d (%s)" % (
                self.__dict__.get("_lanes_owed", {}).get("cpu:reused"), "?" if lanes is None else len(lanes),
                plan["reused"], len(plan["owed"]), ",".join(groups)))
        token = hashlib.sha256(("%s %s %s" % (self.commit, time.time(), os.getpid())).encode()).hexdigest()[:12]
        if self.dry:
            self.say("  would upload %s to R2, dispatch %s mode=wheel (%d shard(s)) on main and wait" % (
                core or "<core wheel>", CPU_WORKFLOW, CPU_SHARDS))
            return None
        url = self.r2_presigned_upload(core, "release-identity/%s/%s/%s" % (self.version, self.commit[:12], core.name))
        prior_url = ""
        prior = self.cpu_runtime_prior()
        if prior:
            prior_url = self.r2_presigned_upload(prior, "release-identity/%s/%s/runtime-units-cpu.tgz" % (
                self.version, self.commit[:12]))
        # IN STAGES (record-stages-1): the owed lanes cut by family, each stage one or more matrix parts with its own
        # artifact, stored here as each part's job ends (cpu_wait_parts); the families as before when nothing is owed
        owed_now = self.lanes_owed("cpu") if not self.dry else None
        stages = self.cpu_github_stages(owed_now) if owed_now else []
        spec = ("stages:" + ";".join("%s*%d=%s" % (s, k, ",".join(sorted(l))) for s, l, k in stages)) if stages \
            else (self.record_families("cpu") or "none")
        parts = (["%s-%dof%d" % (s, i, k) for s, _l, k in stages for i in range(k)] if stages
                 else [str(i) for i in range(CPU_SHARDS)])
        fields = dict(confirm="RUN-HEAVY", mode="wheel", wheel_url=url, wheel_name=core.name,
                      wheel_sha256=sha256(core), source_commit=self.commit, shards=str(CPU_SHARDS),
                      runtime_prior_url=prior_url, token=token, checks=",".join(groups), autograd_entries=entries,
                      rebuild_all="true" if self.rebuild_all() else "false", record_families=spec)
        art = out / "artifacts"
        pending = read_json(out / "run.json") or {}
        if (pending.get("source_commit") == self.commit and pending.get("wheel_sha256") == fields["wheel_sha256"]
                and pending.get("conclusion") is None and pending.get("run_id")):
            # A RUN OF THESE WHEEL BYTES IS STILL GOING (this Mac stopped while it waited): adopt it, never dispatch
            # a second one; its parts are stored as they end
            run_id, link, token = pending["run_id"], pending.get("url", ""), pending.get("token", token)
            parts, stages = pending.get("parts") or parts, [tuple(x) for x in pending.get("stages") or []]
            self.say("  %s run %s of these wheel bytes is still going: adopted (%s)" % (CPU_WORKFLOW, run_id, link))
        else:
            argv = ["workflow", "run", CPU_WORKFLOW, "--ref", "main"]
            for k, v in fields.items():
                argv += ["-f", "%s=%s" % (k, v)]
            rc, _ = self.gh(*argv, log=self.rel / "identity-cpu.log")
            if rc != 0:
                raise StepFailed("could not dispatch %s (see %s)" % (CPU_WORKFLOW, self.rel / "identity-cpu.log"))
            run_id, link = self.cpu_find_run(token)
            self.say("  %s run %s: %s" % (CPU_WORKFLOW, run_id, link))
            # a fresh dir: `gh run download` into the previous run's extraction fails on existing files and leaves
            # the stale checks.json in place (0.8.66 run g, 2026-11-07: the job PASSED, the release read run f's)
            if art.exists():
                shutil.rmtree(art)
        art.mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        run_doc = dict(run_id=run_id, url=link, conclusion=None, source_commit=self.commit,
                       wheel_sha256=fields["wheel_sha256"], shards=CPU_SHARDS, token=token, parts=parts,
                       stages=[list(x) for x in stages])
        (out / "run.json").write_text(json.dumps(run_doc, indent=1) + "\n")
        conclusion = self.cpu_wait_parts(run_id, parts, stages, art, core)
        tmp = out / "artifacts.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        self.gh("run", "download", run_id, "-D", str(tmp), log=self.rel / "identity-cpu.log")
        for child in sorted(tmp.glob("*")) if tmp.is_dir() else []:
            if not (art / child.name).exists():
                child.rename(art / child.name)
        shutil.rmtree(tmp, ignore_errors=True)
        run_doc["conclusion"] = conclusion
        (out / "run.json").write_text(json.dumps(run_doc, indent=1) + "\n")
        ok, why = self.cpu_ok()
        if not ok:
            raise StepFailed("the CPU run did not pass: %s (%s); every finished stage is kept" % (why, link))
        # the column this run recorded, kept by the core wheel's content key (no later freeze records it again);
        # a staged run kept each stage as it ended, so nothing is left owed here
        self.deposit_column("cpu", art, [Path(core)], only=["cpu-wheel-identity-%s" % p for p in parts])
        if taken:
            why += "; %d cpu record(s) taken" % len(taken)
        if plan is not None:
            import release_check_units as U
            at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            failed = getattr(self, "_cpu_soft_groups", set())
            for unit in plan["owed"]:
                group = "correctness" if unit == "install-load" else "adapters" if unit == "adapters" else "autograd"
                if group not in failed:   # a SOFT-failed group's units stay owed for the next run
                    U.record_passed(self.unit_store(), plan, unit, self.commit, at)
        return why

    def cpu_on(self):
        """--cpu-on: `github` (the default: the cpu column and every CPU check group on GitHub's free runners) or
        `laptop` (the cpu column alone, recorded on this Mac from the macOS wheel; AGENTS.md part 2: the CPU column
        is recorded once on whatever machine is at hand)."""
        return getattr(getattr(self, "args", None), "cpu_on", None) or "github"

    def cpu_laptop_out(self):
        return self.identity_dir() / "cpu-laptop"

    def cpu_laptop_record(self):
        """THE CPU COLUMN ON THIS MAC (--cpu-on laptop): tools/identity_wheel_record.py --columns cpu from the installed
        macOS wheel (its host bindings, device="cpu"), the owed lanes only, kept in the advance store under the macOS
        wheel's content key. The release takes it as its cpu column (advance_wheels: the CPU bits agree across
        platforms; the admission compares the cpu column with every GPU column) and runs only the CPU check groups
        its unit plan still owes on GitHub. Nothing runs when every lane is already taken."""
        self.refuse_device_lanes_after_publish("identity-cpu")
        w = self.macos_wheel()
        if not w and not self.dry:
            raise StepFailed("--cpu-on laptop records from the macOS wheel; there is none under %s" % (self.rel / "macos"))
        if not self.dry:
            taken = self.take_records("cpu")
            if self.lanes_owed("cpu") == []:
                return "cpu column: TAKEN from %d record(s) of the same content, RUN 0 (nothing recorded)" % len(taken)
        name = Path(w).name if w else "<macos wheel>"
        digest = sha256(w) if w and not self.dry else "DRY-RUN"

        def argv(out, families, workers, venv=None):
            return ([sys.executable, self.source_recorder(), "--columns", "cpu",
                     "--wheel", str(w or name), "--sha256", "%s=%s" % (name, digest), "--out", str(out),
                     "--python", self.smoke_python() if not self.dry else "python3.12", "--record-families", families]
                    + (["--workers-per-gpu", str(workers)] if workers else [])
                    + (["--venv", str(venv)] if venv else []))
        if self.dry:
            self.say("  identity-cpu: the cpu column records on this Mac in stages, one recorder run per family (%s)"
                     % self.stage_root("cpu"))
            self.must(argv(self.stage_root("cpu") / "<family>", "lane.<the family's owed lanes>", None,
                           self.stage_root("cpu") / ".venv"),
                      log=self.rel / "identity-cpu-laptop.log", what="the cpu column on this Mac from the macOS wheel",
                      cwd=self.src)
            return None
        line = self.staged_record("cpu", w, argv, "the cpu column on this Mac from the macOS wheel")
        return line + " (from %s; the CPU check groups run where the release owes them)" % name

    def cpu_find_run(self, token, tries=24):
        for _ in range(tries):
            rc, out = self.gh("run", "list", "--workflow", CPU_WORKFLOW, "--event", "workflow_dispatch", "--limit", "30",
                              "--json", "databaseId,displayTitle,url")
            for r in (json.loads(out or "[]") if rc == 0 else []):
                if token in r.get("displayTitle", ""):
                    return str(r["databaseId"]), r.get("url", "")
            self.sleep(5)
        raise StepFailed("the dispatched %s run (token %s) never appeared" % (CPU_WORKFLOW, token))

    def cpu_github_stages(self, lanes):
        """[(stage, [lanes], parts)] of the owed cpu LANES: each family a stage (release_content_key.stages), cut
        into ceil(len / per-runner) matrix parts where per-runner is the owed count over CPU_SHARDS (the runners the
        column used before stages), so no runner takes more lanes than it did."""
        import math
        import release_content_key as K
        cap = max(1, math.ceil(len(lanes) / float(CPU_SHARDS)))
        chosen = self.chosen_stages()
        return [(s, l, max(1, math.ceil(len(l) / float(cap)))) for s, l in K.stages(self.advance_families(), lanes)
                if chosen is None or s in chosen]

    def cpu_wait_parts(self, run_id, parts, stages, art, core, poll=120, hours=8):
        """cpu_wait, and AS EACH PART'S JOB ENDS its artifact downloaded into ART; a stage whose every part ended
        cleanly (summary, complete records) is kept in the advance store at once, so a later failure, a cancel or
        this Mac stopping loses only the unfinished stages. The run's conclusion."""
        got, kept = set(p.name[len("cpu-wheel-identity-"):] for p in Path(art).glob("cpu-wheel-identity-*")), set()
        deadline = time.time() + hours * 3600
        while time.time() < deadline:
            rc, out = self.gh("run", "view", run_id, "--json", "status,conclusion,jobs")
            doc = json.loads(out or "{}") if rc == 0 else {}
            for job in doc.get("jobs") or []:
                name = str(job.get("name") or "")
                part = next((p for p in parts if name.endswith("cpu column " + p)), None)
                if part is None or part in got or job.get("conclusion") != "success":
                    continue
                dest = Path(art) / ("cpu-wheel-identity-" + part)
                if dest.exists():
                    shutil.rmtree(dest)
                rc_d, _ = self.gh("run", "download", run_id, "-n", dest.name, "-D", str(dest),
                                  log=self.rel / "identity-cpu.log")
                if rc_d == 0:
                    got.add(part)
            for stage, lanes, k in stages:
                names = ["%s-%dof%d" % (stage, i, k) for i in range(k)]
                if stage in kept or not set(names) <= got:
                    continue
                dirs = [Path(art) / ("cpu-wheel-identity-" + n) for n in names]
                errors = [e for d in dirs for e in summary_errors(read_json(d / SUMMARY), ["cpu"])
                          + self.stage_records_complete(d)]
                if errors:
                    self.say("  cpu stage %s not kept: %s" % (stage, "; ".join(errors)[:300]))
                    kept.add(stage)   # judged; it stays owed
                    continue
                path = self.deposit_column("cpu", art, [Path(core)], only=[d.name for d in dirs], lanes=lanes,
                                           stage=stage)
                kept.add(stage)
                self.say("  cpu stage %s: %d lane(s) kept: %s" % (stage, len(lanes), path))
            if doc.get("status") == "completed":
                self.advance_refresh()
                return doc.get("conclusion")
            self.sleep(poll)
        self.advance_refresh()
        raise StepFailed("%s run %s did not finish within %d h; every finished stage is kept" % (
            CPU_WORKFLOW, run_id, hours))

    def cpu_wait(self, run_id, poll=120, hours=8):
        deadline = time.time() + hours * 3600
        while time.time() < deadline:
            rc, out = self.gh("run", "view", run_id, "--json", "status,conclusion")
            doc = json.loads(out or "{}") if rc == 0 else {}
            if doc.get("status") == "completed":
                return doc.get("conclusion")
            self.sleep(poll)
        raise StepFailed("%s run %s did not finish within %d h" % (CPU_WORKFLOW, run_id, hours))

    def cpu_runtime_prior(self):
        """A tgz of the newest passing cpu runtime unit receipts this machine retains, or None."""
        import runtime_qualifier_units as units
        import tarfile
        sources = self.runtime_unit_sources("gate-nvidia") + [
            p for root in self.state_roots()
            for p in sorted(root.glob("*/*/identity-wheels/cpu/artifacts/cpu-wheel-checks/runtime/units"))]
        dest = self.identity_dir() / "runtime-prior-cpu"
        staged = units.stage_prior(sources, dest, ("cpu",))
        if not staged:
            return None
        tgz = self.identity_dir() / "runtime-units-cpu.tgz"
        with tarfile.open(tgz, "w:gz") as tar:
            tar.add(str(dest), arcname=".")
        return tgz

    def r2_presigned_upload(self, path, key, days=2):
        """PUT PATH to R2 at KEY (credentials stay on this Mac) and return a presigned GET of it."""
        import box_persist
        import bincache
        creds = box_persist.load_creds()
        put = bincache.presign("PUT", key, 3600, creds)
        status = bincache.http_put(put, str(path))
        if status not in (200, 201):
            raise StepFailed("R2 upload of %s failed (HTTP %s)" % (Path(path).name, status))
        return bincache.presign("GET", key, int(days * 86400), creds)

    # ------------------------------------------------------------------ admission + data-only repack
    def admitted(self):
        return self.state.get("identity_admitted") if (self.state.get("identity_admitted") or {}).get(
            "source_commit") == self.commit else None

    def all_record_dirs(self):
        dirs = []
        for vendor in ("nvidia", "amd"):
            try:
                dirs += record_dirs(self.gate_out(vendor) / "identity")
            except Exception:   # no candidate wheels: nothing recorded there
                pass
        dirs += record_dirs(self.apple_identity_out()) + record_dirs(self.cpu_out() / "artifacts")
        # the records of the same content taken from the advance store (take_records)
        dirs += record_dirs(self.identity_dir() / "taken") + record_dirs(self.cpu_laptop_out())
        return dirs

    def step_identity_admit(self):
        """IDENTITY-ADMIT (--identity-on-wheels): every column of this release's one run admitted at once on
        ref/<commit12> from the frozen source, then the admitted table repacked into the core and macOS wheels."""
        if not self.single():
            return "skipped (no --identity-on-wheels)"
        done = self.admitted()
        if done and self.repacked_ok():
            return "admitted at %s; wheels repacked (exists)" % done["commit"][:12]
        owed = [step for step in ("gate-nvidia", "gate-amd", "gate-apple", "identity-cpu") if not self.recorded(step)]
        if owed:
            names = {"gate-nvidia": "nvidia", "gate-amd": "amd", "gate-apple": "apple", "identity-cpu": "cpu"}
            raise StepFailed("owed: %s (%s not passed): nothing is admitted; every column recorded so far is kept by "
                             "its content key, so a rerun records only what is owed" % (
                                 ", ".join(names[s] for s in owed), ", ".join(owed)))
        # THE UNION OF THE STAGES: a Mac column recorded in stages (staged_record) is complete only when every lane
        # of the release is in exactly one taken stage (advance_cover takes each lane from one stored record); a
        # stage still owed is named and nothing is admitted
        # (gate-apple / identity-cpu pass only when nothing is owed; this re-reads the store for a column this
        # freeze recorded in stages, where a stage may have been dropped from the store since)
        staged = [c for c in ("apple", "cpu") if self.stage_root(c).is_dir()
                  and not (c == "apple" and self.apple_identity_ok()[0])]
        if not self.dry and staged:
            self.advance_refresh()
            missing = [line for column in staged for line in [self.owed_stage_line(column)] if line]
            if missing:
                raise StepFailed("%s: nothing is admitted; every kept stage is taken by a rerun, which records only "
                                 "these" % "; ".join(missing))
            for column in staged:
                self.take_records(column)
        dirs = self.all_record_dirs()
        if self.dry:
            self.say("  would admit %d record dir(s) on ref/%s and repack the core and macOS wheels" % (len(dirs), self.commit[:12]))
            return None
        if not dirs:
            # every column reused every lane: the table at the freeze already holds this release's bits. THE SHIPPED
            # REFERENCES STILL BELONG TO THIS RELEASE (lane verify-ships, 2026-12-02): the ledger, the training columns,
            # the public tape / endpoint references and the k-means card are written for this freeze and repacked
            # (admit_data_only); the reference audit refuses a wheel whose references are another admission's
            commit = self.admit_data_only()
        else:
            commit = self.admit_records(dirs)
        import identity_at_freeze
        if not identity_at_freeze.source_equal(self.src, self.commit, commit, admission=True):
            raise StepFailed("the admission commit %s is not source-equal to the freeze %s" % (commit[:12], self.commit[:12]))
        table = self.admitted_table(commit)
        receipts = self.repack(table, self.extended_members())
        self.commit_evidence()
        doc = dict(source_commit=self.commit, commit=commit, branch="ref/" + self.commit[:12], recorded=len(dirs),
                   table_sha256=sha256(table), repacked=receipts, at=dt.datetime.now(dt.timezone.utc).isoformat(),
                   soft_failures=self.soft_failures())
        # the wheels as repacked: what the steps after this one ship and compare to (Release.publication_gate)
        doc["wheels"] = self.admitted_wheels() if hasattr(self, "admitted_wheels") else {}
        self.state["identity_admitted"] = doc
        self.save()
        write_json(self.identity_dir() / "admitted.json", doc)
        os.environ[REFERENCE_ENV] = "%s:%s" % (self.commit, commit)
        return "admitted %d record dir(s) at %s (ref/%s); repacked %s" % (
            len(dirs), commit[:12], self.commit[:12], ", ".join(sorted(receipts)))

    def admitted_table(self, commit):
        """The table of the admission COMMIT, written to identity-wheels/admitted-table.json (what the repack ships)."""
        table = self.identity_dir() / "admitted-table.json"
        table.write_bytes(subprocess.run(["git", "-C", str(self.src), "show", "%s:%s" % (commit, TABLE)],
                                         capture_output=True, check=True).stdout)
        return table

    def evidence_roots(self):
        """Every fetched results dir of this release's one run: the gates' outs, the Apple column, the CPU artifacts."""
        roots = []
        for vendor in ("nvidia", "amd"):
            try:
                roots.append(self.gate_out(vendor))
            except Exception:   # no candidate wheels: nothing recorded there
                pass
        taken = sorted(p for p in (self.identity_dir() / "taken").glob("*/*") if p.is_dir())
        return [r for r in roots + [self.apple_identity_out(), self.cpu_out() / "artifacts", self.cpu_laptop_out()]
                + taken if Path(r).is_dir()]

    def commit_evidence(self):
        """THE IN-REPO EVIDENCE (verify-complete, Andrew 2026-11-26): every staged evidence part of the fetched
        columns written into verification/latest/<column>/ of the admission tree (each column replaced whole by a
        new commit's parts), committed and pushed on ref/<commit12> beside the admission. A human reads it at
        `git show ref/<commit12>:verification/latest/<column>/MANIFEST.json`. The admission commit is unchanged
        (verification/latest/ is a record output, identity_at_freeze.RECORD_OUTPUTS)."""
        import verification_evidence
        tree = self.identity_dir() / "admit-tree"
        branch = "ref/" + self.commit[:12]
        columns = verification_evidence.install(self.evidence_roots(), tree=tree, commit=True,
                                                say=lambda m: self.say("  " + m))
        if columns:
            self.must(["git", "-C", str(tree), "push", "-q", "origin", "%s:%s" % (branch, branch)],
                      what="pushing the verification evidence on " + branch, log=self.rel / "identity-evidence-push.log")
        return columns

    def admit_records(self, dirs):
        """tools/admit_identity_columns.sh --build-host over DIRS in an admission tree at the freeze; the commit."""
        import reference_refresh
        tree = self.admission_tree()
        branch = "ref/" + self.commit[:12]
        log = self.rel / "identity-admit.log"
        env = dict(PYTHON=sys.executable, EVIDENCE=str(self.identity_dir() / "admit-evidence"),
                   REF_TAG="ref-" + self.commit[:12])
        # the verifier runs from the installed macOS wheel (the Apple column's venv) when it exists: every binding,
        # the exact bytes; the source tree alone needs host bindings this script never built (0.8.66 run k)
        # (the installed package itself cannot emit: _identity._checkout_root() walks up from the package dir for
        # tools/identity_break.py, so the verifier runs from the frozen tree WITH the wheel's compiled artifacts placed in it)
        # (2026-11-09: the Apple column's venv is a throwaway under a temp dir, gone after the record; the package is
        # the macOS wheel's own `mojolearn/` tree, the same bytes pip installed, unpacked into a temp dir here)
        unpacked = None
        wheel = self.macos_wheel()
        if wheel and Path(wheel).is_file():
            import tempfile
            import zipfile
            unpacked = Path(tempfile.mkdtemp(prefix="identity-admit-wheel-"))
            with zipfile.ZipFile(wheel) as z:
                z.extractall(unpacked)
            if (unpacked / "mojolearn" / "__init__.py").is_file():
                env["ADMIT_WHEEL_PACKAGE"] = str(unpacked / "mojolearn")
        # the script is the tooling's (HEAD), copied into the frozen tree and run there (it cds to its own root):
        # the source is frozen, the tooling runs from HEAD; the copy is never committed (only the NEXT paths are).
        # The reuse-check it runs is the tooling's too (lane admit-content-key, 2026-12-02: the frozen tree's
        # identity_columns.py had no --content-keys), with the content-key module it imports.
        for tool in ADMIT_TOOLING:
            shutil.copy2(ROOT / tool, tree / tool)
        # THE CONTENT KEY AT THE ADMISSION (lane admit-content-key, 2026-12-02; AGENTS.md part 4: "a verdict is reused
        # automatically for the same bytes"): the 0.9.0 run TOOK Apple and CPU records of the same content from the
        # advance store and its reuse-check then refused them because their lane closure had moved since the commit
        # they were made at. The reuse-check now admits a taken record's rows for the lanes its stored key covers
        # under the key of this freeze's wheels (computed there from these wheel sets at this commit).
        import release_content_key as K
        keys_file = self.identity_dir() / "reuse-content-keys.json"
        K.write_reuse_keys(keys_file, self.commit, self.identity_dir() / "taken",
                           {cls: self.advance_wheels(cls) for cls in ("apple", "cpu", "nvidia", "ptx", "amd")})
        env["REUSE_CONTENT_KEYS"] = str(keys_file)
        # THE TOOLING'S BATCH DECLARATIONS (lane admit-batch-decl, 2026-12-02): a lane the frozen harness left without
        # a batch declaration recorded `n/a:UNDECLARED` on every column and the admission refused it (0.9.0:
        # `fn-rankdata/base: missing parts ['batch']`). The admission takes that value as the n/a sentence the
        # TOOLING's harness (HEAD) declares for the lane, when every column carries it (tools/admit_batch_decl.py).
        import admit_batch_decl as B
        decls_file = self.identity_dir() / "batch-decls.json"
        decls = B.declarations(ROOT)
        decls_file.write_text(json.dumps(decls, indent=1, sort_keys=True) + "\n")
        env["BATCH_DECLS"] = str(decls_file)
        # THE LEDGER'S FACTS (lane verify-ships, 2026-12-02): the script writes the identity ledger from the published
        # table (tools/identity_ledger.py); these say which records this run recorded and which it took by content key
        env["LEDGER_FACTS"] = str(self.ledger_facts(dirs))
        # THE PUBLIC TAPE AND ENDPOINT REFERENCES (lane admit-tamper-owed, 2026-12-02): the script's SELFTEST
        # (`verify --tamper-test`) judges the public checks against the tree's _verification_light_reference.py and
        # _verification_api_reference.py, which fingerprint their fixtures; 0.9.0's were from 0.8.63 / 0.8.67.dev0 and
        # read OWED ("reference fixture source is stale", "endpoint fixtures changed"), so the admission refused. They
        # are admitted HERE, before the script runs, from this release's captures (tools/public_reference_capture.py:
        # the records' public-references/<column>/, or identity-wheels/public-references/<column>/ fetched from a
        # capture job), fail closed; a column still owed leaves them as they are and the SELFTEST names it.
        fixture_paths = self.place_verify_fixtures(tree)
        public_paths = self.admit_public(tree)

        # CROSS-VENDOR AGREEMENT IN FULL (AGENTS.md part 4): every lane is selected, the kept families' too, so the
        # admission regenerates and compares every lane's columns, new records and kept ones together (a kept lane
        # keeps its committed records; a part without agreeing Apple, NVIDIA, AMD and cpu columns is refused)
        selected = ["--lanes", ",".join(self.family_lanes()[1])]
        try:
            p = subprocess.run(["bash", "tools/admit_identity_columns.sh", "--build-host", *selected, *dirs],
                               cwd=str(tree),
                               env=dict(os.environ, **env), capture_output=True, text=True)
        finally:
            if unpacked is not None:
                shutil.rmtree(unpacked, ignore_errors=True)
        log.write_text((p.stdout or "") + (p.stderr or ""))
        paths = reference_refresh.parse_admit_next(p.stdout or "")
        if p.returncode != 0 or not paths:
            raise StepFailed("the admission refused (rc %s; %s)" % (p.returncode, log))
        # the single-device verify commands' references, admitted in the same step and the same commit as the lane
        # tables (verify-complete, Andrew 2026-11-26): every column's capture equal, else nothing is admitted
        import admit_extended_references as X
        try:
            paths = list(paths) + fixture_paths + public_paths + X.admit(self.evidence_roots(), tree=tree, commit=self.commit,
                                                         say=lambda m: self.say("  " + m))
        except X.AdmitError as exc:
            raise StepFailed("the single-device verify references were refused: %s" % exc)
        self.must(["git", "-C", str(tree), "add", "--", *paths], what="staging the admission")
        self.must(["git", "-C", str(tree), "commit", "-q", "-m",
                   "Admit identity columns of release %s at %s (the one run on the built wheels)\n\n"
                   "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" % (self.version, self.commit[:12])],
                  what="committing the admission")
        self.must(["git", "-C", str(tree), "push", "-q", "-u", "origin", "%s:%s" % (branch, branch)],
                  what="pushing " + branch, log=self.rel / "identity-admit-push.log")
        return subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()

    def ledger_facts(self, dirs):
        """The identity ledger's facts (tools/identity_ledger.py --facts), written to identity-wheels/ledger-facts.json:
        the release, the freeze, each record of DIRS by sha256 as `run` or `content-key` (the taken dir: records of the
        same content from the advance store), and the input wheels of the repack (the ledger is inside the output, so
        the output digests are in the repack receipt, which names the ledger's digest)."""
        taken = str(self.identity_dir() / "taken")
        admitted_by = {}
        for d in dirs:
            how = "content-key" if str(Path(d).resolve()).startswith(str(Path(taken).resolve())) else "run"
            for f in sorted(Path(d).glob("*.identical.json")):
                admitted_by[sha256(f)] = how
        repack = {}
        for platform, wheel in (("linux", self.split_final("linux")), ("macos", self.macos_wheel())):
            if wheel and Path(wheel).is_file():
                repack[platform] = dict(input_sha256=sha256(wheel), file=Path(wheel).name)
        doc = dict(release=self.version, source_commit=self.commit, admitted_by=admitted_by, repack=repack,
                   where=("full records: verification/records/identity/<file> at the admission commit on branch ref/%s; "
                          "identity-run logs: verification/latest/<column>/ on ref/%s and the run's R2 evidence "
                          "(tools/box_persist.py fetch)" % (self.commit[:12], self.commit[:12])))
        path = self.identity_dir() / "ledger-facts.json"
        write_json(path, doc)
        return path

    def admission_tree(self):
        tree = self.identity_dir() / "admit-tree"
        if not (tree / ".git").exists():
            self.must(["git", "-C", str(self.src), "worktree", "add", "-B", "ref/" + self.commit[:12], str(tree),
                       self.commit], what="the admission tree", log=self.rel / "identity-admit-tree.log")
        return tree

    def admit_data_only(self):
        """NOTHING RECORDED (every lane reused), lane verify-ships 2026-12-02: the table at the freeze ships, and the
        references beside it are written for THIS freeze in an admission commit on ref/<commit12>: the patched verify
        fixtures, the public tape / endpoint references and the k-means card from this release's captures
        (admit_public), the single-device references (admit_extended_references), the identity ledger (every record
        `kept`) and the training columns (tools/identity_ledger.py). The admission commit, its paths all record
        outputs."""
        import admit_extended_references as X
        import identity_ledger
        tree = self.admission_tree()
        paths = self.place_verify_fixtures(tree) + self.admit_public(tree)
        try:
            paths += X.admit(self.evidence_roots(), tree=tree, commit=self.commit, say=lambda m: self.say("  " + m))
        except X.AdmitError as exc:
            raise StepFailed("the single-device verify references were refused: %s" % exc)
        facts = json.loads(Path(self.ledger_facts([])).read_text())
        paths += identity_ledger.write(tree, None, facts)
        branch = "ref/" + self.commit[:12]
        self.must(["git", "-C", str(tree), "add", "--", *paths], what="staging the admission")
        self.must(["git", "-C", str(tree), "commit", "-q", "-m",
                   "Admit the shipped references of release %s at %s (every lane reused; ledger, training columns, "
                   "public references)\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
                   % (self.version, self.commit[:12])], what="committing the admission")
        self.must(["git", "-C", str(tree), "push", "-q", "-u", "origin", "%s:%s" % (branch, branch)],
                  what="pushing " + branch, log=self.rel / "identity-admit-push.log")
        return subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()

    def place_verify_fixtures(self, tree):
        """THE VERIFY FIXTURES PATCHED AFTER THE FREEZE (lane verify-getstate-timing, 2026-12-02; Andrew: patch verify,
        repack, no refreeze): each identity_at_freeze.VERIFY_FIXTURES module the tooling (HEAD) holds in other bytes
        than the frozen tree is copied into the admission tree BEFORE the public references are admitted (their
        fixture fingerprints must be this module's: admit_public refuses a capture of other fixture bytes) and is
        committed with the admission; extended_members then repacks it into the core and macOS wheels, which the
        publish ships (shipped_wheel). 0.9.0: _verify_api_estimators.py, whose `__getstate__` endpoint captured
        fit_loop_'s wall seconds. The relative paths placed."""
        import identity_at_freeze
        placed = []
        for rel in identity_at_freeze.VERIFY_FIXTURES:
            src, dst = ROOT / rel, Path(tree) / rel
            if not src.is_file() or not dst.is_file():
                raise StepFailed("verify fixture %s is missing from the tooling or the admission tree" % rel)
            if src.read_bytes() != dst.read_bytes():
                shutil.copy2(src, dst)
                self.say("  verify fixture %s placed from the tooling (repacked into the wheels)" % rel)
            # EVERY fixture whose tree bytes differ from the freeze is committed with the admission, also one a
            # previous (resumed) run already placed: returning only this run's copies left the 0.9.0 admission
            # commit without the patch, so extended_members saw no change and the published wheels shipped the
            # frozen fixtures beside references captured with the patched ones (public endpoints read OWED).
            if subprocess.run(["git", "-C", str(tree), "diff", "--quiet", self.commit, "--", rel],
                              capture_output=True).returncode == 1:
                placed.append(rel)
        return placed

    def public_reference_roots(self):
        """Where public tape / endpoint captures are looked for: the records' roots and the fetched capture jobs'
        dir identity-wheels/public-references/ (tools/ops/public_reference_capture_job.sh)."""
        extra = self.identity_dir() / "public-references"
        return self.evidence_roots() + ([str(extra)] if extra.is_dir() else [])

    def admit_public(self, tree):
        """tools/admit_public_references.py into TREE (in its own process: it loads the tree's verifier modules under a
        package stub); the written paths. A refusal (two columns differ) fails the step; an owed column is said and
        nothing is written for that reference (the SELFTEST then reads OWED and names it)."""
        roots = [str(r) for r in self.public_reference_roots()]
        if not roots:
            self.say("  admit-public: no capture roots; the public references stay as built")
            return []
        argv = [sys.executable, str(ROOT / "tools" / "admit_public_references.py"), "--tree", str(tree)]
        for r in roots:
            argv += ["--from", r]
        p = subprocess.run(argv, capture_output=True, text=True)
        log = self.rel / "identity-admit-public.log"
        log.write_text((p.stdout or "") + (p.stderr or ""))
        if p.returncode not in (0, 3):
            raise StepFailed("the public tape / endpoint references were refused (rc %s; %s)" % (p.returncode, log))
        written = []
        for line in (p.stdout or "").splitlines():
            if line.startswith("ADMIT-PUBLIC-OWED "):
                self.say("  OWED " + line[len("ADMIT-PUBLIC-OWED "):] + " (tools/ops/public_reference_capture_job.sh)")
            elif line.startswith("ADMIT-PUBLIC-NEXT "):
                written = [x for x in line[len("ADMIT-PUBLIC-NEXT "):].split(",") if x]
        for path in written:
            self.say("  admit-public: %s from this release's captures" % path)
        return written

    def repack_dir(self):
        return self.identity_dir() / "repacked"

    def extended_members(self):
        """{wheel member: admitted file} of the single-device verify references the admission wrote (the repack
        replaces their `admitted: false` placeholders)."""
        import admit_extended_references as X
        out = {}
        for profile in X.REFERENCED:
            path = self.identity_dir() / "admit-tree" / X.REFERENCE_DIR / (profile + ".json")
            if path.is_file() and (read_json(path) or {}).get("admitted"):
                out["mojolearn/verify_reference/extended/%s.json" % profile] = str(path)
        # the public tape / endpoint references when the admission commit changed them (admit_public), and the
        # verify fixtures it carries patched (place_verify_fixtures; wheel_table_repack.VERIFY_FIXTURE_MODULES)
        import identity_at_freeze
        tree = self.identity_dir() / "admit-tree"
        # the identity ledger, the k-means card and the release's training columns (lane verify-ships, 2026-12-02;
        # tools/identity_ledger.py, admit_public): the built wheels carry the freeze's copies under the same names
        import identity_ledger
        record = Path(identity_ledger.COLUMNS_DIR).name
        members = {rel: "mojolearn/" + rel.split("bindings/mojolearn/", 1)[1] for rel in (
            "bindings/mojolearn/_verification_light_reference.py", "bindings/mojolearn/_verification_api_reference.py",
            *identity_at_freeze.VERIFY_FIXTURES, str(identity_ledger.LEDGER),
            "bindings/mojolearn/reference_cards/kmeans.identical.fp32.v1.card")}
        for cls in identity_ledger.GPU_CLASSES:
            members[str(identity_ledger.COLUMNS_DIR / (cls + ".json"))] = "mojolearn/identity_columns/%s/%s.json" % (
                record, cls)
        for rel, member in members.items():
            # the tree's bytes against the freeze (not HEAD's): a placed fixture ships even if a commit missed it
            changed = subprocess.run(["git", "-C", str(tree), "diff", "--quiet", self.commit, "--", rel],
                                     capture_output=True)
            if (tree / rel).is_file() and changed.returncode == 1:
                out[member] = str(tree / rel)
        return out

    def repack(self, table, extra=None):
        import wheel_table_repack as W
        receipts = {}
        for platform, wheel in (("linux", self.split_final("linux")), ("macos", self.macos_wheel())):
            if not wheel:
                continue
            doc = W.repack(wheel, table, self.repack_dir() / platform, extra)
            # THE REFERENCE AUDIT (lane verify-ships, 2026-12-02): each reference ships once, none is a placeholder,
            # none is older than this admission (tools/verify_reference_audit.py); a refused wheel is not shipped
            import verify_reference_audit as A
            problems = A.audit(doc["output"]["path"], commit=self.commit)
            if problems:
                raise StepFailed("the repacked %s wheel's references were refused: %s" % (platform, "; ".join(problems[:6])))
            path = self.repack_dir() / platform / (Path(wheel).name + ".repack.json")
            path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
            receipts[platform] = str(path)
        return receipts

    def repacked_ok(self):
        done = self.admitted() or {}
        for platform, receipt in (done.get("repacked") or {}).items():
            doc = read_json(receipt) or {}
            out = Path((doc.get("output") or {}).get("path") or "/nonexistent")
            if not out.is_file() or sha256(out) != doc["output"]["sha256"]:
                return False
        return bool(done)

    def shipped_wheel(self, platform, wheel):
        """The bytes a publish ships: under --identity-on-wheels the repacked core / macOS wheel (its receipt names
        the gated input's sha256), every other wheel as built."""
        if not self.single() or wheel is None or platform not in ("linux", "macos"):
            return wheel
        done = self.admitted()
        if not done:
            raise StepFailed("--identity-on-wheels: identity-admit has not run; nothing is published before the one run is admitted")
        receipt = (done.get("repacked") or {}).get(platform)
        if not receipt:
            return wheel   # nothing recorded: the wheel ships as built
        doc = read_json(receipt) or {}
        if doc.get("input", {}).get("sha256") != sha256(wheel):
            raise StepFailed("the %s repack receipt was made from other bytes than the gated wheel" % platform)
        return Path(doc["output"]["path"])

    def reference_env(self):
        """Re-export the admission commit for the ledger (a resumed release reads it from the state)."""
        done = self.admitted()
        if self.single() and done:
            os.environ[REFERENCE_ENV] = "%s:%s" % (self.commit, done["commit"])
