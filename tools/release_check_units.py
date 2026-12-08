#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DEVICE CHECKS AS LANE-LIKE UNITS (Andrew 2026-11-05: "include autograd entries, framework adapters and the
install/load check IN the verification process as additional things; then if verify works we release").

tools/release.py --identity-on-wheels only. The 24 autograd entries (tools/autograd_smoke.py ENTRIES), the framework
adapter smoke (its phases run-torch and max-training run as one process, so one unit) and the
install/load check (plugin and kernel-set load, PTX selection, the GPU language-model check, API coverage:
tools/qualify_verifier_wheel.py --no-identity-lanes) are UNITS with what an identity lane has:

  a record per device class   <store>/<device class>/<unit>/<key12>.json: status, the unit's key, and a digest of
                              its output where it prints numbers (autograd DIGEST / PASS lines, the adapter phase
                              results); a pass verdict where it only loads;
  a key                       what the unit exercises, by the existing closure tooling:
                                autograd compiled checks  the Mojo import closure of their source
                                                          (tools/compile_closures.py closure_of) + pixi.lock + the
                                                          builder and runner tools; they are built on the box from
                                                          source, so no wheel member is in the key;
                                autograd Python entries   the test file / probe runner + the package's Python import
                                                          closure (python_closure: not derivable since the walk,
                                                          tools/lane_select.py, is deleted, so the closure is
                                                          unavailable and the unit runs) + the bytes of every native
                                                          member of the vendor's wheels;
                                adapters                  the adapter runner tools + the package's Python closure of
                                                          `mojolearn` + every native member's bytes;
                                install/load              no closure can be proved (it exercises the whole wheel): the
                                                          digest of every wheel member EXCEPT the reference table,
                                                          identity_columns/COMMIT, *.dist-info/* and _version.py, plus
                                                          the qualifier's own bytes, so a table- or metadata-only
                                                          change never forces it;
  the identity rule           the newest PASS record of the same device class and unit with the same key is
                              REUSED and the unit does not run; anything else runs, once.

    python3 tools/release_check_units.py plan --vendor nvidia --device-class nvidia-sm_89 --source-root SRC \\
        --wheel W ... --store DIR --json owed.json          (on the Mac, before any rental; runs nothing)
    python3 tools/release_check_units.py run --vendor nvidia --plan owed.json --python VENV_PY --wheel W ... \\
        --bin-dir BIN --out DIR                             (on the box, in the one box job)

Tests: tools/test_release_check_units.py (no device: the runners are faked).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

SCHEMA = "mojolearn.release-check-unit.v1"
PLAN_SCHEMA = "mojolearn.release-check-plan.v1"
SUMMARY = "check-units.json"
INSTALL_LOAD = "install-load"
ADAPTERS = "adapters"
NATIVE = (".so", ".dylib", ".metallib", ".ptx", ".hsaco", ".cubin", ".bin")
#: wheel members a table- or metadata-only change touches, never part of the install/load key
NOT_LOADED = ("mojolearn/verify_reference/table.json", "mojolearn/identity_columns/COMMIT", "mojolearn/_version.py")
ADAPTER_TOOLS = ("tools/adapter_gate.py", "tools/adapter_wheel_smoke.py", "tools/check_native_adapters.py")
AUTOGRAD_TOOLS = ("tools/autograd_smoke.py", "tools/gate_autograd_artifacts.py")
LOAD_TOOLS = ("tools/qualify_verifier_wheel.py",)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def safe(unit):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", unit)


def units():
    """Every unit name: install-load, adapters, autograd/<entry> (the registry's 24, in order)."""
    import autograd_smoke as AS
    return [INSTALL_LOAD, ADAPTERS] + ["autograd/" + e["name"] for e in AS.ENTRIES]


def entry(unit):
    import autograd_smoke as AS
    name = unit.split("/", 1)[1]
    return next(e for e in AS.ENTRIES if e["name"] == name)


#: build manifests that carry the source commit among their build facts: digested with these fields dropped
PROVENANCE_FIELDS = {"PTX_BASELINE.json": ("source_commit",)}
#: build manifests that list the files of both tiers of their set directory: digested on their identical rows only
TIER_MANIFESTS = {"PTX_BASELINE.json": ("files", "indexes")}


def _identical_rows(rows):
    """The rows of a tier manifest list ({file: <path in the set directory>, ...}) of the identical tier, in order;
    None when the list is not that shape (the whole file is then digested)."""
    if not isinstance(rows, list) or not all(isinstance(r, dict) and isinstance(r.get("file"), str) for r in rows):
        return None
    return [r for r in rows if r["file"].split("/", 1)[0] == "identical"]


def member_digest(member, data):
    """sha256 of one member's bytes; a PROVENANCE_FIELDS manifest without its source-commit fields; a TIER_MANIFESTS
    manifest with only its identical rows. Unparsable or of another shape: the whole file (fail closed). (The rule of
    the old column records' content key, tools/release_content_key.py member_digest, deleted with the old Python
    verify; at 838ad63a2e.)"""
    name = member.rsplit("/", 1)[-1]
    drop = PROVENANCE_FIELDS.get(name)
    tiered = TIER_MANIFESTS.get(name)
    if drop or tiered:
        try:
            doc = json.loads(data)
        except ValueError:
            return sha256_bytes(data)
        if not isinstance(doc, dict):
            return sha256_bytes(data)
        doc = {k: v for k, v in doc.items() if k not in (drop or ())}
        for field in tiered or ():
            if field in doc:
                rows = _identical_rows(doc[field])
                if rows is None:
                    return sha256_bytes(data)
                doc[field] = rows
        return digest(doc)
    return sha256_bytes(data)


def wheel_members(wheels):
    """{member: sha256} over WHEELS (members of several wheels never collide: core and plugins are disjoint). A build
    manifest that names the source commit among its build facts (the PTX set's PTX_BASELINE.json) is digested without
    that field (member_digest), so the freeze's commit never moves a unit key (AGENTS.md part 4, 2026-12-01: every
    check runs once per content)."""
    out = {}
    for w in wheels:
        with zipfile.ZipFile(w) as z:
            for info in z.infolist():
                if not info.filename.endswith("/"):
                    out[info.filename] = member_digest(info.filename, z.read(info.filename))
    return out


def natives(members):
    return {m: d for m, d in members.items() if m.endswith(NATIVE)}


def files_of(root, rels):
    out = {}
    for rel in sorted(set(rels)):
        p = Path(root) / rel
        out[rel] = sha256_file(p) if p.is_file() else None
    return out


def python_closure(root, seeds_from):
    """The package's Python import closure of the mojolearn modules SEEDS_FROM (files) import: None, always, since
    the walk (tools/lane_select.py _python_closure) is deleted with the old Python
    verify (at 838ad63a2e). An unknown closure is never a reason to reuse: the unit simply runs."""
    return None


def unit_key(unit, root, members):
    """{files, natives, members, closure_available}: what UNIT exercises (module docstring), and its digest."""
    key = dict(unit=unit, files={}, natives={}, members={}, closure_available=True)
    if unit == INSTALL_LOAD:
        key["files"] = files_of(root, LOAD_TOOLS)
        key["members"] = {m: d for m, d in members.items() if m not in NOT_LOADED and ".dist-info/" not in m}
    elif unit == ADAPTERS:
        closure = python_closure(root, ["tools/adapter_wheel_smoke.py"])
        key["closure_available"] = closure is not None
        key["files"] = files_of(root, list(ADAPTER_TOOLS) + list(closure or []))
        key["natives"] = natives(members)
    else:
        e = entry(unit)
        if "source" in e:
            import compile_closures
            try:
                mojo = compile_closures.closure_of(Path(root), [Path(root) / e["source"]])
                key["files"] = dict(sorted(mojo.items()))
            except Exception:
                key["closure_available"] = False
            key["files"].update(files_of(root, list(AUTOGRAD_TOOLS) + ["pixi.lock"]))
        else:
            test = e.get("pytest", "").split("::")[0]
            seeds = [test] if test else ["tools/autograd_smoke.py"]
            closure = python_closure(root, seeds)
            key["closure_available"] = closure is not None
            key["files"] = files_of(root, list(AUTOGRAD_TOOLS) + seeds + list(closure or []))
            key["natives"] = natives(members)
    key["digest"] = digest({k: key[k] for k in ("unit", "files", "natives", "members")})
    return key


def records(store, device, unit):
    d = Path(store) / device / safe(unit)
    out = []
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            out.append(json.loads(p.read_text()))
        except ValueError:
            continue
    return sorted(out, key=lambda r: r.get("at", ""), reverse=True)


def decide(key, history, device):
    """("reuse", record) or ("run", reason): the identity lanes' rule over the unit's own key."""
    if not key.get("closure_available"):
        return "run", "the unit's closure cannot be computed"
    why = []
    for rec in history:
        if rec.get("schema") != SCHEMA or rec.get("device_class") != device:
            continue
        if rec.get("status") != "passed":
            why.append("%s: %s" % (rec.get("at"), rec.get("status")))
            continue
        if (rec.get("key") or {}).get("digest") == key["digest"]:
            return "reuse", rec
        old = rec.get("key") or {}
        changed = sorted(k for part in ("files", "natives", "members")
                         for k in set(old.get(part) or {}) | set(key.get(part) or {})
                         if (old.get(part) or {}).get(k) != (key.get(part) or {}).get(k))
        why.append("changed since %s: %s" % (rec.get("at"), ", ".join(changed[:5])))
        break   # the newest passing record decides, as for a lane
    return "run", "; ".join(why) or "no record for this device class"


def plan(vendor, device, root, wheels, store, reuse=True):
    """A unit whose key (its files, the exact native bytes, the wheel members it reads) matches its newest passing
    record is reused (AGENTS.md part 4, Andrew 2026-11-28: reuse is the default); every other unit runs. With
    REUSE False (release.py --rebuild-all) every unit runs."""
    members = wheel_members(wheels)
    rows = []
    for unit in units():
        if vendor == "cpu" and unit.startswith("autograd/") and "source" in entry(unit):
            continue   # compiled device-check executables: GPU only
        key = unit_key(unit, root, members)
        decision, detail = (decide(key, records(store, device, unit), device) if reuse
                            else ("run", "full run (--rebuild-all)"))
        rows.append(dict(unit=unit, decision=decision, key=key,
                         **({"reused": detail.get("at"), "record_digest": detail.get("digest")} if decision == "reuse"
                            else {"reason": detail})))
    owed = [r["unit"] for r in rows if r["decision"] == "run"]
    return dict(schema=PLAN_SCHEMA, vendor=vendor, device_class=device, units=rows, owed=owed,
                reused=len(rows) - len(owed))


# ---------------------------------------------------------------- running the owed units (on the box)
def output_digest(log):
    """A digest of the deterministic numeric lines a check printed (DIGEST / PASS lines), or None."""
    try:
        lines = [l.strip() for l in Path(log).read_text(errors="replace").splitlines()
                 if re.search(r"DIGEST|^PASS\b", l.strip())]
    except OSError:
        return None
    return sha256_bytes("\n".join(sorted(lines)).encode()) if lines else None


class Runner:
    def __init__(self, a, run=subprocess.run):
        self.a, self.run = a, run
        self.out = Path(a.out)
        #: the adapters unit's venv interpreter once that unit ran and its venv imports torch: the autograd torch
        #: entries run under it (one torch per gate: the identity venv holds the wheels and numpy only)
        self.torch_python = None
        self.adapters_venv = None  # the adapters unit's scratch venv (adapter_gate.scratch_venv), dropped by main
        #: the tools/adapter_gate.py TORCH_ENV file the adapters unit wrote for that interpreter, or None
        self.torch_env = None
        #: this process's environment as the job started it, taken before any unit runs: every unit's subprocess
        #: gets this copy explicitly, so nothing a unit changes in this process reaches a later one (0.8.66 run t,
        #: AMD gate: after the check-order change the compiled autograd checks lost the Mojo runtime; the cause was
        #: the reused binaries' RUNPATH, autograd_smoke.compiled_env, but no unit inherits another's mutation either)
        self.base_env = dict(os.environ)

    def record(self, row, status, digest_=None, detail=""):
        rec = dict(schema=SCHEMA, unit=row["unit"], device_class=self.plan["device_class"], vendor=self.plan["vendor"],
                   status=status, digest=digest_, detail=detail[:400], key=row["key"],
                   source_commit=self.a.source_commit, at=self.a.at)
        d = self.out / "records" / self.plan["device_class"] / safe(row["unit"])
        d.mkdir(parents=True, exist_ok=True)
        (d / (row["key"]["digest"][:12] + ".json")).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
        return rec

    def install_load(self, row):
        out = self.out / "install-load"
        cmd = [sys.executable, str(TOOLS / "qualify_verifier_wheel.py"), "--installed-python", self.a.python,
               "--expected-version", self.a.version, "--expected-source-commit", self.a.source_commit,
               "--scope", "cpu-only" if self.plan["vendor"] == "cpu" else "expanded", "--no-identity-lanes",
               "--output", str(out)]
        p = self.run(cmd, capture_output=True, text=True)
        doc = {}
        try:
            doc = json.loads((out / "results.json").read_text())
        except (OSError, ValueError):
            pass
        ok = p.returncode == 0 and doc.get("status") in ("PASSED", "PASSED_CPU_ONLY")
        return self.record(row, "passed" if ok else "failed", None, doc.get("reason", "") if not ok else "")

    def autograd(self, rows):
        if not rows:
            return []
        out = self.out / "autograd" / "autograd-smoke.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        names = [r["unit"].split("/", 1)[1] for r in rows]
        cmd = [sys.executable, str(TOOLS / "autograd_smoke.py"), "run", "--vendor", self.plan["vendor"],
               "--bin-dir", self.a.bin_dir, "--python", self.a.python, "--out", str(out),
               "--entries", ",".join(names)]
        if self.torch_python:
            cmd += ["--torch-python", self.torch_python]
        if self.torch_python and self.torch_env:
            cmd += ["--torch-env", self.torch_env]
        self.run(cmd, capture_output=True, text=True, env=dict(self.base_env))
        try:
            got = {r["name"]: r for r in json.loads(out.read_text()).get("rows", [])}
        except (OSError, ValueError, AttributeError):
            got = {}
        recs = []
        for row in rows:
            r = got.get(row["unit"].split("/", 1)[1]) or {}
            ok = r.get("status") == "ok" and r.get("rc") == 0
            recs.append(self.record(row, "passed" if ok else "failed", output_digest(r.get("log", "")) if ok else None,
                                    "" if ok else "status %s rc %s" % (r.get("status"), r.get("rc"))))
        return recs

    def adapters(self, row):
        import adapter_gate as AG
        out = self.out / "adapters"
        # the adapters venv is the gate's one torch for the autograd entries after it: a scratch venv kept until
        # main ends (drop_venv there), never inside the evidence folder
        self.adapters_venv = AG.scratch_venv()
        rec = AG.run(self.plan["vendor"], sys.executable, out, self.a.wheel, env=dict(self.base_env),
                     venv=self.adapters_venv)
        ok = bool(rec.get("ok"))
        self.torch_python = self.adapters_torch_python(out)
        self.torch_env = self.write_torch_env(out, rec) if self.torch_python else None
        phases = {}
        for name in AG.PHASES:
            for p in sorted(out.glob(name + "*/*.json")) + sorted(out.glob(name + ".json")):
                try:
                    phases[p.name] = json.loads(p.read_text())
                except ValueError:
                    pass
        return self.record(row, "passed" if ok else "failed", digest(phases) if ok and phases else None,
                           "" if ok else str(rec.get("why", "")))

    def write_torch_env(self, out, rec):
        """<out>/TORCH_ENV: the adapters venv's interpreter and the environment the torch entries run with, as
        overrides of the job's environment: the smoke's own (REC env_overrides, adapter_wheel_smoke's phase
        variables) with adapter_gate.framework_env computed NOW, after torch is installed (on AMD torch/lib first:
        the probes import mojolearn before torch, and without it the ROCm torch import failed, 0.8.66 run t)."""
        import adapter_gate as AG
        venv = self.adapters_venv
        smoke = AG.apply_overrides(rec.get("env_overrides") or {}, self.base_env)
        smoke.update(AG.SMOKE_PHASE_ENV)
        env = AG.framework_env(self.plan["vendor"], venv, smoke)
        path = Path(out) / AG.TORCH_ENV
        path.parent.mkdir(parents=True, exist_ok=True)  # the unit's own folder, whether or not the gate made it
        path.write_text(json.dumps(dict(python=self.torch_python, env=AG.env_overrides(env, self.base_env)),
                                   indent=1, sort_keys=True) + "\n")
        return str(path)

    def adapters_torch_python(self, out):
        """The adapters venv's interpreter when it imports torch (the wheel's own `[torch]` extra, installed by the
        smoke's install-torch phase), with torchvision added ONCE here from the index that torch build came from
        (real-model-smoke needs it; autograd_smoke.ensure_torchvision), or None. Whether the adapter phases
        passed does not matter: the torch install is what the autograd entries need."""
        import adapter_gate as AG
        import autograd_smoke as AS
        py = AG.venv_python(self.adapters_venv) if self.adapters_venv is not None else ""
        if not py or not Path(py).is_file() or not AS.has_module(py, "torch"):
            return None
        if not AS.has_module(py, "torchvision"):
            AS.ensure_torchvision(py, Path(out) / "ensure-torchvision.log")
        return py

    def main(self):
        import adapter_gate as AG
        try:
            return self._main()
        finally:
            AG.drop_venv(self.adapters_venv)

    def _main(self):
        self.plan = json.loads(Path(self.a.plan).read_text())
        if self.plan.get("schema") != PLAN_SCHEMA:
            raise SystemExit("release_check_units: not a check plan")
        self.out.mkdir(parents=True, exist_ok=True)
        owed = [r for r in self.plan["units"] if r["decision"] == "run"]
        print("check-units: %s: REUSED %d / RUN %d" % (self.plan["device_class"], self.plan["reused"], len(owed)),
              flush=True)
        results = {}
        # install-load, then adapters, then the autograd entries: the adapters unit's fresh venv is the gate's one
        # torch (the wheel's `[torch]` extra) and the autograd torch entries run under it. Run before them, they
        # found no torch anywhere (0.8.66 run j, both GPU gates: import-torch-smoke SKIPPED, real-model-smoke
        # "torch or torchvision is not installed"); no harness is installed twice.
        for row in owed:
            if row["unit"] == INSTALL_LOAD:
                results[row["unit"]] = self.install_load(row)
        for row in owed:
            if row["unit"] == ADAPTERS:
                results[row["unit"]] = self.adapters(row)
        for rec in self.autograd([r for r in owed if r["unit"].startswith("autograd/")]):
            results[rec["unit"]] = rec
        summary = dict(schema=SCHEMA + "+summary", device_class=self.plan["device_class"], vendor=self.plan["vendor"],
                       source_commit=self.a.source_commit, plan=self.plan,
                       units={r["unit"]: dict(decision=r["decision"], status=(results.get(r["unit"]) or {}).get(
                           "status", "reused" if r["decision"] == "reuse" else "not run")) for r in self.plan["units"]})
        bad = sorted(u for u, s in summary["units"].items() if s["status"] not in ("passed", "reused"))
        summary["ok"] = not bad
        (self.out / SUMMARY).write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
        print("check-units: %s%s" % ("PASSED" if not bad else "FAILED ", ", ".join(bad[:8])), flush=True)
        return 0 if not bad else 1


def compose_reused(plan_doc, out, source_commit):
    """The check-units summary of a plan that owes nothing: every unit reused from its record, nothing run (the
    same document a box run with no owed unit writes). Refused when the plan owes a unit."""
    if plan_doc.get("owed"):
        raise ValueError("the plan owes %d unit(s); a summary is composed only when nothing is owed" % len(plan_doc["owed"]))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(schema=SCHEMA + "+summary", device_class=plan_doc["device_class"], vendor=plan_doc["vendor"],
                   source_commit=source_commit, plan=plan_doc, ok=True,
                   units={r["unit"]: dict(decision="reuse", status="reused") for r in plan_doc["units"]})
    (out / SUMMARY).write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    return summary


def record_passed(store, plan_doc, unit, source_commit, at, digest_=None):
    """A unit record for UNIT of PLAN_DOC that passed outside Runner (gate-apple's adapter smoke, the GitHub CPU
    checks), written straight into STORE."""
    row = next(r for r in plan_doc["units"] if r["unit"] == unit)
    rec = dict(schema=SCHEMA, unit=unit, device_class=plan_doc["device_class"], vendor=plan_doc["vendor"],
               status="passed", digest=digest_, detail="", key=row["key"], source_commit=source_commit, at=at)
    d = Path(store) / plan_doc["device_class"] / safe(unit)
    d.mkdir(parents=True, exist_ok=True)
    (d / (row["key"]["digest"][:12] + ".json")).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return rec


def summary_errors(doc, plan_doc=None):
    """Why a check-units.json does not prove every unit passed or was reused, or []."""
    if not doc or doc.get("schema") != SCHEMA + "+summary":
        return ["no check-units summary"]
    bad = sorted(u for u, s in (doc.get("units") or {}).items() if s.get("status") not in ("passed", "reused"))
    if plan_doc is not None and set((doc.get("units") or {})) != {r["unit"] for r in plan_doc.get("units", [])}:
        bad.append("the summary covers other units than the plan")
    return ["unit %s did not pass" % u if not u.startswith("the ") else u for u in bad]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--vendor", required=True, choices=("nvidia", "amd", "apple", "cpu"))
    p.add_argument("--device-class", required=True)
    p.add_argument("--source-root", required=True)
    p.add_argument("--wheel", action="append", required=True)
    p.add_argument("--store", required=True)
    p.add_argument("--json", required=True)
    p.add_argument("--rebuild-all", action="store_true",
                   help="run every unit (default: a unit whose key matches its newest passing record is reused)")
    r = sub.add_parser("run")
    r.add_argument("--plan", required=True)
    r.add_argument("--python", required=True, help="the venv interpreter the wheels are installed in")
    r.add_argument("--wheel", action="append", required=True)
    r.add_argument("--bin-dir", default="")
    r.add_argument("--version", required=True)
    r.add_argument("--source-commit", required=True)
    r.add_argument("--at", default="")
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        doc = plan(a.vendor, a.device_class, a.source_root, a.wheel, a.store, reuse=not a.rebuild_all)
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        print("check-units plan %s: REUSED %d / RUN %d" % (a.device_class, doc["reused"], len(doc["owed"])))
        return 0
    if not a.at:
        import datetime as dt
        a.at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return Runner(a).main()


if __name__ == "__main__":
    sys.exit(main())
