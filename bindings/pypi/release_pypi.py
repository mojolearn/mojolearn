#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PYTHON ADAPTER'S PUBLICATION STEPS OF A RELEASE ROUND (lane RELSPLIT, 2026-12-05): PyPI is a property of the
Python adapter, not of the core.

tools/release.py stays the ONE driver of a release round: it freezes, builds the Linux sets, runs the measurement
build (`tools/release.py candidate`), packs, gates and records, and it registers every step in its one step graph
(STEP_TABLE, PIPELINES, AFTER, wire_rehearsal). The steps that put the Python wheels on a package index are
implemented here, as a mixin of its Release class (the pattern of the old tools/release_identity_wheels.py, deleted;
at 838ad63a2e):

  testpypi-rehearsal   step_testpypi_rehearsal, have_testpypi_rehearsal and the rehearsal_* helpers (the gated wheels
                       on TestPyPI, every package set resolved there, every sha256 compared, the macOS wheel
                       installed and imported; release_testpypi_rehearsal.py beside this file)
  publish-core-linux   } step_publish_* -> publish(): one platform's wheel through release_linux_publish.sh beside
  publish-nvidia       }   this file (a GitHub release, then .github/workflows/release-provenance.yml, Trusted
  publish-amd          }   Publishing to PyPI); on_pypi / published_marker read what PyPI already serves;
  publish-meta-linux   }   core_receipt names the receipt mojolearn-core publishes on
  publish-macos        }
  finish-line          step_finish_line, finish_bytes: `pip download --no-deps` from PyPI, sha256 only
  published            step_published, have_published, published_ok: one CPU job on a free GitHub runner
                       (.github/workflows/published-check.yml running release_published_install.py beside this file)

Every method body is the one tools/release.py had, moved verbatim, except that the driver's own module globals it
reads (sha256, StepFailed, SPLIT_PACKAGES, PUBLISH_STEPS, REHEARSAL_STEP, ...) are read through `R`, the driver's
module, which tools/release.py binds right after importing this file (`release_pypi.R = sys.modules[__name__]`). So
every name resolves where it did before, at call time: the same StepFailed / StepHeld classes run_step catches, the
same tables, and a test that patches the driver's module patches what these steps see.

ANOTHER ADAPTER (an R package, a C library) adds its own module beside this one (its own tree) with its own step
methods, registers its steps in the driver's graph and appends its mixin to tools/release.py ADAPTER_RELEASE_STEPS;
nothing here changes. Tests: tools/test_release_testpypi_rehearsal.py, test_release_published_bytes.py,
test_release_publish_command.py, test_release_severable.py, test_release_split.py, test_release_no_hands.py (fakes
only: no index, no box, no device).
"""
import datetime as dt
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request

#: tools/release.py, the driver (its module object; bound by the driver right after it imports this file)
R = None


class PyPIRelease:
    """The Python adapter's publication steps of tools/release.py's Release (a mixin; Release lists it first)."""

    # ------------------------------------------------------------ publication
    def on_pypi(self, wheel):
        """True when PyPI already serves this exact file (name and sha256), in
        the project the wheel's name says (mojolearn, mojolearn-nvidia, mojolearn-amd)."""
        project = wheel.name.split("-")[0].replace("_", "-")
        url = f"https://pypi.org/pypi/{project}/{self.version}/json"
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                files = json.load(r).get("urls", [])
        except Exception:
            return False
        return any(f.get("filename") == wheel.name and f.get("digests", {}).get("sha256") == R.sha256(wheel)
                   for f in files)

    def published_marker(self, wheel):
        """gpu_plugin.json of the file PyPI already serves under this wheel's name, else None."""
        project = wheel.name.split("-")[0].replace("_", "-")
        try:
            with urllib.request.urlopen(f"https://pypi.org/pypi/{project}/{self.version}/json", timeout=20) as r:
                url = next((f["url"] for f in json.load(r).get("urls", []) if f.get("filename") == wheel.name), None)
            if url is None:
                return None
            local = self.rel / "published" / wheel.name
            local.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, local)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:  # this version is not on PyPI yet: nothing published to reuse
                return None
            raise R.StepFailed(f"cannot read the published {wheel.name}: {exc}") from exc
        except Exception as exc:
            raise R.StepFailed(f"cannot read the published {wheel.name}: {exc}") from exc
        return R.wheel_marker(local)

    def publish(self, platform, wheel, smoke):
        """Publish ONE platform's wheel, built from the frozen source. The
        publisher runs from the tooling checkout (its tag names the tooling;
        MOJOLEARN_ARTIFACT_SOURCE_COMMIT pins the wheel's source witness).
        A split plugin carries no source witness: the core it was packed and
        smoked with does, and the receipt names the plugin by sha256."""
        target = self.args.publish
        if target is None:
            raise R.StepHeld("publication needs an explicit --publish none|testpypi|pypi; stopping here")
        # testpypi-rehearsal uploads through this same path with the target set to TestPyPI for its thread
        rehearsing = getattr(self._tl, "publish_target", None) == "testpypi"
        if rehearsing:
            target = "testpypi"
        witness = self.linux_final() if platform in R.SPLIT_PACKAGES and platform != "linux" else wheel
        # --identity-on-wheels: the core and macOS wheels ship repacked with the admitted table (data only)
        wheel = self.shipped_wheel(platform, wheel) if not self.dry else wheel
        if not self.dry and wheel and witness and R.wheel_commit(witness) != self.commit:
            raise R.StepFailed(f"the {platform} wheel {wheel.name} records source {R.wheel_commit(witness)}, not the frozen "
                             f"{self.commit}")
        # A FILE ALREADY ON PYPI IS DONE (lane release-no-hands): checked before the pre-publication gate,
        # which only decides whether to upload; it never refuses what the index already serves.
        if not rehearsing and not self.dry and wheel and self.on_pypi(wheel):
            return "already on PyPI"
        if not rehearsing and not self.dry and wheel and platform in R.SPLIT_PACKAGES and platform != "linux":
            published = self.published_marker(wheel)
            # 0.8.37 (2026-10-10): a refreeze after a plugin published rebuilds that plugin with new bytes
            # (LINUX_PAYLOAD.json names the source commit), and PyPI never takes a filename twice. The loader
            # admits a plugin on version, arch directories and gpu_plugin.json only (_backend.py), so the
            # published plugin serves the new core exactly when its marker equals the new build's.
            if published is not None:
                if published != R.wheel_marker(wheel):
                    raise R.StepFailed(f"PyPI already has {wheel.name} with a different gpu_plugin.json; "
                                     "a new version is needed")
                return "already on PyPI (published from an earlier freeze; gpu_plugin.json equal)"
        # NOTHING REACHES PyPI UNREHEARSED (Andrew 2026-11-06): the TestPyPI rehearsal passed for these exact bytes
        if target == "pypi" and not rehearsing and not self.dry and wheel:
            covered = ((self.recorded(R.REHEARSAL_STEP) or {}).get("wheels") or {}).get(platform)
            if covered != R.sha256(wheel):
                raise R.StepFailed(f"the TestPyPI rehearsal has not passed for {wheel.name} (sha256 {R.sha256(wheel)[:12]}); "
                                 f"run {R.REHEARSAL_STEP} first; nothing went to PyPI")
        if not self.dry:
            held = self.plan_blocks_publication()
            if held:
                raise R.StepFailed("the release plan names evidence that is still missing: " + "; ".join(held[:8]))
            ready, reasons = self.publication_gate(stage="pre", platform=platform, wheel=wheel)
            if not ready:
                raise R.StepFailed(("publication requires both candidate gates: " if reasons[0].startswith("candidate gate")
                                  else "identity-admit has not admitted these bytes: " if self.single()
                                  else "release requirements ledger blocks publication: ") + "; ".join(reasons))
        else:
            try:  # a dry run reports the verdict; it never writes the ledger
                ready, reasons = self.publication_gate(stage="pre", platform=platform, wheel=wheel)
                self.say(f"  pre-publication gate ({platform}): " + ("READY" if ready else
                         f"would block on {len(reasons)} row(s): " + "; ".join(r[:160] for r in reasons[:5])))
            except (ValueError, OSError, KeyError, subprocess.CalledProcessError, R.StepFailed) as error:
                self.say(f"  pre-publication gate ({platform}): not evaluated ({error})")
        if not self.dry and self.gpu_smoke() and platform in R.PLUGIN_PACKAGES \
                and R.receipt_plugins(smoke).get(wheel.name) != R.sha256(wheel):
            raise R.StepFailed(f"the {platform} smoke receipt {smoke} did not install {wheel.name}")
        day = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
        tag = f"alpha-api-{self.version}-{platform}-{day}"
        work = self.rel / (f"{R.REHEARSAL_STEP}/publish-{platform}" if rehearsing else f"publish-{platform}")
        env = dict(MOJOLEARN_ARTIFACT_SOURCE_COMMIT=self.commit,
                   MOJOLEARN_REQUIREMENTS_LEDGER=str(self.base / "requirements.json"))
        if self.single():
            # THE PUBLISH ADMISSION IS identity-admit's (post-ledger-once, Andrew 2026-11-07): the publisher binds
            # the plain facts it admitted (bindings/pypi/release_linux_publish.sh MOJOLEARN_ADMITTED_FACTS) instead of
            # bundling and re-deriving the requirements ledger (release_publish_admission.py bundle / wheels).
            facts = self.admitted_facts()
            if not self.dry:
                path = work / "admitted-facts.json"
                R.write_json(path, facts)
                env["MOJOLEARN_ADMITTED_FACTS"] = str(path)
        if getattr(self.args, "owner_waiver", None):
            env["MOJOLEARN_OWNER_WAIVER"] = str(Path(self.args.owner_waiver).resolve())
        if self.single() and (self.admitted() or {}).get("repacked"):
            # the publish admission accepts the data-only repack of a qualified wheel by its receipt
            env["MOJOLEARN_REPACK_RECEIPTS"] = ":".join(sorted(self.admitted()["repacked"].values()))
        notes = self.smoke_notes(platform)
        if notes:
            env["MOJOLEARN_ALPHA_SMOKE_NOTES"] = json.dumps(notes, sort_keys=True)
        # the preverified route (qualification_reuse, no receipt attached): the light-smoke route and its admission
        # checker over the old wheel smoke's receipt are gone with the old release gate
        # (lane verify-in-core round 3, sub-lane T3, 2026-12-08); the core verify's columns are the release's check
        route = ["--preverified"]
        self.must(["bash", "bindings/pypi/release_linux_publish.sh", wheel or f"<{platform} wheel>", tag, target, work,
                   *route], env=env,
                  log=work.parent / f"publish-{platform}.log", what=f"publish {platform} to {target}")
        return f"{target} via {tag} (source {self.commit[:12]}, tooling {self.tooling_commit[:12]})"

    # ------------------------------------------------------------ testpypi-rehearsal (before the first publish)
    #: platform -> its publish step; the order TestPyPI takes them in (the core first, the vendors, the Linux
    #: mojolearn once all three are there, the macOS wheel), as the real publish does
    REHEARSAL_ORDER = ("linux", "nvidia", "amd", "linux-meta", "macos")
    #: pip resolution attempts while TestPyPI's simple pages catch up with an upload (30 s apart)
    REHEARSAL_ATTEMPTS = 6

    def platform_publish(self):
        return {p["platform"]: p["publish"] for p in self.PIPELINES.values()}

    def rehearsal_ready(self):
        """The platforms whose publish step could run now except for the rehearsal: every check it needs done,
        and every package it requires on the index ready too (in REHEARSAL_ORDER)."""
        by_step = {step: platform for platform, step in self.platform_publish().items()}
        ready = []
        for platform in self.REHEARSAL_ORDER:
            step = self.platform_publish().get(platform)
            if step is None:
                continue
            needs = self.NEEDS.get(step, [])
            own = [d for d in needs if d not in R.PUBLISH_STEPS and d != R.REHEARSAL_STEP]
            deps = [by_step[d] for d in needs if d in R.PUBLISH_STEPS]
            if all(self.recorded(d) for d in own) and all(d in ready for d in deps):
                ready.append(platform)
        return ready

    def rehearsal_wheel(self, platform):
        """The bytes the publish of PLATFORM ships (the gated wheel; under --identity-on-wheels its data-only repack)."""
        wheel = self.macos_wheel() if platform == "macos" else self.split_final(platform)
        return self.shipped_wheel(platform, wheel) if wheel else None

    @staticmethod
    def rehearsal_requires(platform):
        """The other platforms whose package PLATFORM's package requires on the index."""
        return tuple(d for d in R.LINUX_RESOLVES.get(platform, ()) if d != platform) if platform != "macos" else ()

    def rehearsal_upload(self, platform, wheel):
        """Put PLATFORM's gated wheel on TestPyPI through the release's own publisher, unless TestPyPI already
        holds exactly these bytes. Other bytes under the same file name FAIL: TestPyPI never takes a name twice."""
        import release_testpypi_rehearsal as TR
        project, digest = TR.wheel_project(wheel), R.sha256(wheel)
        try:
            state, served = TR.testpypi_file_state(project, self.version, wheel.name, digest)
        except Exception as error:   # noqa: BLE001 - any read failure stops before PyPI
            raise R.StepFailed(f"cannot read TestPyPI for {wheel.name}: {error}") from error
        if state == "same":
            return f"{wheel.name}: already on TestPyPI with the gated sha256 (not uploaded again)"
        if state == "different":
            raise R.StepFailed(TR.different_bytes_reason(wheel.name, served, digest, self.version))
        step = self.platform_publish()[platform]
        self._tl.publish_target = "testpypi"
        try:
            out = getattr(self, "step_" + step.replace("-", "_"))()
        finally:
            self._tl.publish_target = None
        result = out[0] if isinstance(out, tuple) else out
        for attempt in range(1, self.REHEARSAL_ATTEMPTS + 1):
            state, served = TR.testpypi_file_state(project, self.version, wheel.name, digest)
            if state == "same":
                return f"{wheel.name}: uploaded to TestPyPI ({result})"
            if state == "different":
                raise R.StepFailed(TR.different_bytes_reason(wheel.name, served, digest, self.version))
            self.say(f"  TestPyPI does not list {wheel.name} yet (attempt {attempt}/{self.REHEARSAL_ATTEMPTS})")
            self.sleep(30)
        raise R.StepFailed(f"{wheel.name} was dispatched to TestPyPI ({result}) but TestPyPI does not serve it")

    def rehearsal_checks(self, ready, wheels, local, out, index):
        """(problems, rows): (a) every package set resolved through INDEX (our names from TestPyPI only) for each
        platform tag and Python version the wheels declare, against the expected set and the gated sha256;
        (b) each rehearsed file downloaded and hashed; (c) the macOS wheel installed into a fresh venv and
        imported. LOCAL: platforms whose upload was skipped (their gated file is offered from out/local).
        The two venvs are throwaways under a temp dir removed on return; OUT keeps logs and records only."""
        import tempfile
        scratch = Path(tempfile.mkdtemp(prefix="rehearsal-venvs-"))
        try:
            return self._rehearsal_checks(ready, wheels, local, out, index, scratch)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def _rehearsal_checks(self, ready, wheels, local, out, index, scratch):
        import concurrent.futures
        import release_testpypi_rehearsal as TR
        pip_venv = scratch / "pip-venv"
        self.must([self.smoke_python(), "-m", "venv", pip_venv], what="the rehearsal's pip venv")
        pip_python = pip_venv / "bin" / "python"
        links = None
        if local:
            links = out / "local"
            links.mkdir(parents=True, exist_ok=True)
            for platform in local:
                shutil.copy2(wheels[platform], links / wheels[platform].name)
        local_files = {wheels[p].name for p in local}
        expect = {p: (wheels[p].name, R.sha256(wheels[p])) for p in ready}
        # (a) the package sets: root project, the platforms it installs, its own wheel (extras, tags, Pythons)
        sets = [(R.SPLIT_PACKAGES[k][0], R.LINUX_RESOLVES[k], wheels[k]) for k in R.LINUX_RESOLVES
                if k in ready and all(d in ready for d in R.LINUX_RESOLVES[k])]
        if "macos" in ready:
            sets.append((TR.wheel_project(wheels["macos"]), ("macos",), wheels["macos"]))
        jobs = []
        for project, members, own in sets:
            meta = TR.wheel_metadata(own)
            want = {TR.wheel_project(wheels[m]): expect[m] for m in members}
            for root in [project] + [f"{project}[{e}]" for e in meta["extras"]]:
                for python in TR.python_versions(meta):
                    jobs.append((root, TR.wheel_platform(own), python, want))
        rows, problems = [], []

        def resolve(job):
            root, plat, python, want = job
            slug = re.sub(r"[^A-Za-z0-9.]+", "_", f"{root}-{plat}-py{python}")
            report = out / "resolve" / f"{slug}.json"
            report.parent.mkdir(parents=True, exist_ok=True)
            for attempt in range(1, self.REHEARSAL_ATTEMPTS + 1):
                if report.exists():
                    report.unlink()
                rc = self.run(TR.resolve_command(pip_python, index.url, f"{root}=={self.version}", plat, python,
                                                 report, links), log=out / "resolve" / f"{slug}.log")
                if rc == 0:
                    break
                self.sleep(30)
            label = f"pip install {root}=={self.version} on {plat} py{python}"
            if rc != 0:
                return label, [f"pip could not resolve it (exit {rc}; {out / 'resolve' / (slug + '.log')})"]
            return label, TR.judge_resolution(R.read_json(report), want, self.version, index.served, local_files)

        def download(platform):
            wheel = wheels[platform]
            dest = out / "bytes" / platform
            if dest.exists():
                shutil.rmtree(dest)
            for attempt in range(1, self.REHEARSAL_ATTEMPTS + 1):
                rc = self.run(TR.download_command(pip_python, index.url, TR.wheel_project(wheel), self.version,
                                                  TR.wheel_platform(wheel), dest), log=out / "bytes" / f"{platform}.log")
                if rc == 0:
                    break
                self.sleep(30)
            got = sorted(dest.glob("*.whl")) if dest.exists() else []
            label = f"TestPyPI bytes of {wheel.name}"
            if rc != 0 or len(got) != 1:
                return label, [f"pip download did not fetch exactly one file (exit {rc}, {[g.name for g in got]})"]
            if got[0].name != wheel.name or R.sha256(got[0]) != R.sha256(wheel):
                return label, [f"TestPyPI served {got[0].name} sha256 {R.sha256(got[0])}, gated {R.sha256(wheel)}"]
            return label, []

        # every resolution and download is independent: all at once, one worker per core
        units = [(resolve, job) for job in jobs] + [(download, p) for p in ready if p not in local]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(units), os.cpu_count() or 1))) as pool:
            done = list(pool.map(lambda unit: unit[0](unit[1]), units))
        for label, found in done:
            rows.append(dict(check=label, problems=found))
            problems += [f"{label}: {p}" for p in found]
        # (c) the macOS wheel from TestPyPI, pinned to the gated sha256, into a fresh venv; import only
        if "macos" in ready:
            wheel = wheels["macos"]
            venv = scratch / "macos-venv"
            req = out / "macos-requirements.txt"
            req.write_text(TR.requirements_text(TR.wheel_project(wheel), self.version, R.sha256(wheel)))
            self.must([self.smoke_python(), "-m", "venv", venv], what="the rehearsal's macOS venv")
            label = f"pip install {wheel.name} from TestPyPI into a fresh venv and import"
            install = TR.install_command(venv, index.url, req) + (["--find-links", str(links)] if links else [])
            found = []
            for attempt in range(1, self.REHEARSAL_ATTEMPTS + 1):
                rc = self.run(install, log=out / "macos-install.log")
                if rc == 0:
                    break
                self.sleep(30)
            if rc != 0:
                found.append(f"pip install exited {rc} ({out / 'macos-install.log'})")
            else:
                rc = self.run(TR.import_command(venv, self.version), log=out / "macos-import.log", cwd=out)
                if rc != 0:
                    found.append(f"import mojolearn exited {rc} ({out / 'macos-import.log'})")
            rows.append(dict(check=label, problems=found))
            problems += [f"{label}: {p}" for p in found]
        return problems, rows

    def rehearsal_hard_problems(self, rows, problems, report):
        """The rehearsal's problems that stop it. HARD: the bytes TestPyPI served differ from the gated sha256
        (and any resolution that came back with another set or hash). SOFT unless --strict
        (tools/release_verdicts.py rehearsal/secondary): a resolution pip could not complete, and a macOS pip
        install from the index that did not complete. The import of the installed bytes stays HARD."""
        if self.strict():
            return problems
        hard = []
        for row in rows:
            label = row.get("check", "")
            for p in row.get("problems") or []:
                secondary = ((label.endswith("into a fresh venv and import") and p.startswith("pip install exited"))
                             or (label.startswith("pip install ") and p.startswith("pip could not resolve it")))
                if secondary:
                    self.soft_fail("testpypi", "rehearsal/secondary", f"{label}: {p}", report)
                else:
                    hard.append(f"{label}: {p}")
        return hard

    def have_testpypi_rehearsal(self, rec):
        """Done when the recorded rehearsal covered every platform ready now, with the bytes they ship now."""
        if self.args.publish != "pypi" or "wheels" not in rec:
            return None
        ready = self.rehearsal_ready()
        wheels = rec.get("wheels") or {}
        if not ready or any(p not in wheels or wheels[p] != R.sha256(self.rehearsal_wheel(p)) for p in ready):
            return None
        return "have the TestPyPI rehearsal of " + ", ".join(ready)

    def step_testpypi_rehearsal(self):
        """THE TESTPYPI REHEARSAL (Andrew 2026-11-06), before the first real publish: the gated wheels uploaded
        to TestPyPI, every package set resolved there (our names from TestPyPI only), every file's sha256 equal to
        the gated wheel's, the macOS wheel installed and imported on this Mac. Any failure stops here: the real
        PyPI has seen nothing (bindings/pypi/release_testpypi_rehearsal.py)."""
        import release_testpypi_rehearsal as TR
        if self.args.publish != "pypi":
            return f"skipped (--publish {self.args.publish}: the TestPyPI rehearsal runs inside --publish pypi)"
        ready = self.rehearsal_ready()
        if self.dry:
            self.say("  would upload to TestPyPI (same bytes already there: not again), resolve every package set "
                     "with our names from TestPyPI only, compare every sha256 and install + import the macOS wheel: "
                     + (", ".join(ready) or "nothing ready yet"))
            return "pending: would rehearse on TestPyPI"
        if not ready:
            return "nothing is ready to publish", dict(platforms=[], wheels={})
        wheels = {p: self.rehearsal_wheel(p) for p in ready}
        missing = [p for p, w in wheels.items() if w is None]
        if missing:
            raise R.StepFailed("TestPyPI rehearsal: no gated wheel for " + ", ".join(missing))
        out = self.rel / R.REHEARSAL_STEP
        out.mkdir(parents=True, exist_ok=True)
        uploads, owed, local = {}, [], []
        for platform in ready:
            wheel = wheels[platform]
            project = TR.wheel_project(wheel)
            limit = TR.testpypi_file_limit(project)
            blocked = [d for d in self.rehearsal_requires(platform) if d in local]
            if wheel.stat().st_size > limit:
                owed.append(f"{wheel.name} is {wheel.stat().st_size} bytes, over TestPyPI's {limit}-byte limit for "
                            f"{project}: OWED, ask TestPyPI for the limit PyPI granted (pypi/support, naming "
                            f"test.pypi.org); not uploaded, checked from the local gated file")
                local.append(platform)
            elif blocked:
                owed.append(f"{wheel.name} not uploaded: it requires {', '.join(blocked)} on the index, which TestPyPI "
                            f"could not take; checked from the local gated file")
                local.append(platform)
            else:
                uploads[platform] = self.rehearsal_upload(platform, wheel)
                self.say("  " + uploads[platform])
        for line in owed:
            self.say("  SKIPPED UPLOAD: " + line)
        with TR.RoutingIndex() as index:
            problems, rows = self.rehearsal_checks(ready, wheels, local, out, index)
            routed = sorted(set(index.requests))
        R.write_json(out / "rehearsal.json", dict(
            schema="mojolearn.release-testpypi-rehearsal.v1", version=self.version, commit=self.commit,
            platforms=ready, wheels={p: dict(file=w.name, sha256=R.sha256(w)) for p, w in wheels.items()},
            uploads=uploads, owed=owed, local=local, checks=rows, routed=routed, problems=problems))
        problems = self.rehearsal_hard_problems(rows, problems, out / "rehearsal.json")
        if problems:
            raise R.StepFailed(f"TestPyPI rehearsal: {problems[0]}"
                             + (f" (+{len(problems) - 1} more)" if len(problems) > 1 else "")
                             + f"; nothing went to PyPI ({out / 'rehearsal.json'})")
        checked = sum(1 for r in rows if r["check"].startswith("pip install ") and " on " in r["check"])
        return (f"TestPyPI rehearsal PASSED for {', '.join(ready)}: {checked} resolutions, "
                f"{len(ready) - len(local)} files' sha256, macOS install+import "
                + ("OK" if "macos" in ready else "not ready") + (f"; OWED: {'; '.join(owed)}" if owed else ""),
                dict(platforms=ready, wheels={p: R.sha256(w) for p, w in wheels.items()}, owed=owed, local=local))

    def core_receipt(self):
        """The receipt mojolearn-core publishes on: a PASSED column that
        installed it (NVIDIA's, else AMD's). The core requires no vendor
        (2026-10-20), so one passing vendor is enough; a failed vendor holds
        only its own package and the Linux mojolearn."""
        if self.dry or not self.gpu_smoke():
            return self.rel / "smoke-linux" / "results.json"
        if self.nvidia_column_ok():
            return self.rel / "smoke-linux" / "results.json"
        if self.amd_column_ok():
            return self.rel / "column-amd" / "results.json"
        raise R.StepFailed("mojolearn-core publishes on a PASSED GPU column; neither NVIDIA nor AMD PASSED")

    def step_publish_meta_linux(self):
        """The file-free Linux `mojolearn`: no smoke installs it (it carries no
        files); it publishes after the core and both vendors (STEP_TABLE)."""
        return self.publish("linux-meta", self.split_final("linux-meta"), None), dict(smoke=None)

    def step_publish_core_linux(self):
        smoke = self.core_receipt()
        if not self.gpu_smoke():
            return self.publish("linux", self.split_final("linux"), None), dict(smoke=None)
        return self.publish("linux", self.split_final("linux"), smoke), dict(smoke=str(smoke))

    def step_publish_nvidia(self):
        if not self.gpu_smoke():
            return self.publish("nvidia", self.split_final("nvidia"), None), dict(smoke=None)
        if not self.dry and not self.nvidia_column_ok():
            raise R.StepFailed("NVIDIA vendor wheel requires the Ada column")
        if not self.dry and self.hopper_required() and not self.hopper_column_ok():
            raise R.StepFailed("NVIDIA vendor wheel requires the Hopper column (a Hopper box was held)")
        smoke = self.rel / "smoke-linux" / "results.json"
        return self.publish("nvidia", self.split_final("nvidia"), smoke), dict(smoke=str(smoke))

    def step_publish_amd(self):
        if not self.gpu_smoke():
            return self.publish("amd", self.split_final("amd"), None), dict(smoke=None)
        smoke = self.rel / "column-amd" / "results.json"
        return self.publish("amd", self.split_final("amd"), smoke), dict(smoke=str(smoke))

    def step_publish_macos(self):
        AG = R.adapter_gate_module()
        if AG.enabled() and not self.dry and not self.apple_adapters_ok()[0] and not (
                self.single() and self.apple_adapter_unit_ok()) and not self.apple_adapters_soft_failed():
            raise R.StepFailed(f"no PASSED adapter smoke for this macOS wheel ({self.apple_adapters_ok()[1]}); "
                             "run gate-apple")
        # Andrew 2026-10-10: identity runs ONCE; a mismatch is a bug to fix, never a reason to rerun.
        # The bundled-table gate is macos-smoke's own self-test job (same wheel,
        # same `verify --tamper-test`); its PASSED receipt for these bytes is
        # required even when publish-macos is run alone. The Apple-vs-previous
        # release cross-diff is deleted: identity is decided by the table admit.
        if self.single():
            # the Apple column recorded from this wheel (or every lane reused) replaces the self-test receipt
            if not self.dry and not (self.apple_identity_ok()[0] or (self.reuse() and self.lanes_owed("apple") == [])):
                raise R.StepFailed("no Apple column for this macOS wheel (%s); run gate-apple" % self.apple_identity_ok()[1])
            return self.publish("macos", self.macos_wheel(), None)
        if not self.gpu_smoke():
            if not self.dry and not self.macos_self_test_passed():
                raise R.StepFailed(f"no PASSED macOS wheel self-test for this wheel ({self.macos_self_test()}); "
                                 "run macos-smoke")
            return (self.publish("macos", self.macos_wheel(), None),
                    dict(smoke=str(self.macos_self_test())))
        smoke = self.rel / "smoke-macos" / "results.json"
        if not self.dry and not R.smoke_passed(smoke, self.macos_wheel()):
            raise R.StepFailed(f"no PASSED macOS smoke receipt for this wheel ({smoke}); run macos-smoke")
        return self.publish("macos", self.macos_wheel(), self.rel / "smoke-macos" / "results.json")

    def finish_bytes(self, platform):
        """THE FINISH LINE, HASH ONLY (lane release-testpypi-rehearsal, Andrew 2026-11-06): what the real PyPI
        serves for PLATFORM is the shipped bytes. `pip download --no-deps` from https://pypi.org/simple for the
        wheel's own platform tag, sha256 compared; nothing is installed or run. The install, the import and the
        package-set resolution ran before the first publish, in testpypi-rehearsal, against the same bytes."""
        import release_testpypi_rehearsal as TR
        final = self.rehearsal_wheel(platform) if not self.dry else None
        project = R.SPLIT_PACKAGES[platform][0] if platform in R.SPLIT_PACKAGES else "mojolearn"
        plat = TR.wheel_platform(final) if final else ("macosx_11_0_arm64" if platform == "macos"
                                                       else "manylinux_2_35_x86_64")
        dest = self.rel / ("finish-linux" if platform == "linux" else f"finish-{platform}")
        for attempt in range(1, 7):
            if dest.exists() and not self.dry:
                shutil.rmtree(dest)
            rc = self.run(TR.pip_base(self.smoke_python() if not self.dry else "python3.12") + [
                "download", "--no-deps", "--no-cache-dir", "--only-binary=:all:", "--platform", plat,
                "--implementation", "cp", "--index-url", TR.PYPI_SIMPLE, "--dest", dest,
                f"{project}=={self.version}"], log=self.rel / f"finish-{platform}-{attempt}.log")
            got = sorted(dest.glob("*.whl")) if not self.dry and dest.exists() else []
            if self.dry or (rc == 0 and final and len(got) == 1 and got[0].name == final.name
                            and R.sha256(got[0]) == R.sha256(final)):
                return f"{project}: PyPI serves {final.name if final else project} with the shipped sha256"
            self.say(f"  pip download failed or differs (attempt {attempt}/6; the index may still be propagating)")
            self.sleep(30)
        raise R.StepFailed(f"PyPI does not serve {project}=={self.version} for {plat} with the shipped sha256 "
                         "(six attempts)")

    def step_finish_line(self):
        """Hash-only: every published file on the real PyPI is the shipped bytes. Nothing after the first publish
        installs or runs anything; testpypi-rehearsal installed, imported and resolved before it."""
        if self.args.publish != "pypi":
            return "skipped (not published to PyPI)"
        published = self.published_platforms()
        if not published:
            return "nothing published yet", dict(platforms=[])
        done = [self.finish_bytes(p) for p in published]
        pending = [self.PIPELINES[p]["platform"] for p in self.PIPELINES
                   if self.PIPELINES[p]["platform"] not in published]
        return "; ".join(done) + (f"; not yet published: {', '.join(pending)}" if pending else ""), \
            dict(platforms=published)

    # ------------------------------------------------------------ published (post stage)
    PUBLISHED_SCHEMA = "mojolearn.release-published-check.v3"
    PUBLISHED_WORKFLOW = "published-check.yml"

    def published_out(self):
        """Where the published check's report lands: <commit12>/published-check/published-report.json."""
        return self.rel / "published-check"

    def published_candidates(self):
        """{file name: sha256} of the shipped wheel of every platform this release published (None: one is missing
        on this Mac)."""
        out = {}
        for platform in self.published_platforms():
            wheel = self.rehearsal_wheel(platform)
            if not wheel or not Path(wheel).is_file():
                return None
            out[Path(wheel).name] = R.sha256(wheel)
        return out

    def published_ok(self):
        """(ok, why): a passed published-check report for this version and exactly this release's published files,
        equal to its own re-derivation from the retained request.json."""
        import release_published_install as published_tool
        out = self.published_out()
        doc, req = R.read_json(out / "published-report.json"), R.read_json(out / "request.json") or {}
        if not doc:
            return False, f"no published report at {out}"
        if doc.get("schema") != self.PUBLISHED_SCHEMA or doc.get("version") != self.version:
            return False, f"the report at {out} is a {doc.get('schema')} report for {doc.get('version')}"
        try:
            fresh = published_tool.judge(out)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return False, f"the report at {out} cannot be re-derived: {type(exc).__name__}: {exc}"
        if fresh != doc:
            return False, f"the report at {out} differs from its re-derivation from request.json"
        if doc.get("status") != "passed" or doc.get("exit_code") != 0:
            kind = published_tool.failure_kind(doc) or published_tool.CHECK_FAILED
            if kind == published_tool.INDEX_LAG:
                # no verdict on the bytes (0.8.66 run v, 2026-11-08): the step runs again, the record refuses it
                return False, (f"published INDEX LAG (not a hash mismatch): "
                               f"{doc.get('failure_why') or published_tool.NOTHING_RESOLVED}; "
                               "run published again once the index lists the files")
            return False, (f"published status {doc.get('status')} ({kind.upper().replace('-', ' ')}): "
                           + str(doc.get("failure_why") or doc.get("error") or "")[:300])
        candidates = self.published_candidates()
        if candidates is None or req.get("candidates") != candidates:
            return False, "the published report compared other files than this release's published wheels"
        return True, "PASSED " + " ".join("%s=%s/%s" % (r.get("id"), r.get("completed"), r.get("expected"))
                                          for r in doc.get("coverage", [])) + (f" ({doc['runner']})" if doc.get("runner") else "")

    def step_published(self):
        """published: ONE CPU job on a free GitHub runner (.github/workflows/published-check.yml): every published
        file downloaded from PyPI with the candidate's sha256, `pip install mojolearn==<version>`, `import
        mojolearn`, `python -m mojolearn verify --quick`. No GPU, no box (Andrew 2026-11-27). Different bytes FAIL
        with both hashes; nothing is rerun to make a failure pass."""
        if self.args.publish != "pypi":
            return "skipped (not published to PyPI)"
        published = self.published_platforms()
        if not published:
            return "nothing published yet", dict(platforms=[])
        if "linux-meta" not in published:
            raise R.StepFailed(f"published: the Linux `mojolearn` {self.version} is not published yet "
                             f"(published: {', '.join(published)}), so `pip install mojolearn=={self.version}` "
                             "cannot run; run published again once it is")
        if self.dry:
            return (f"would dispatch {self.PUBLISHED_WORKFLOW} for {self.version} ({', '.join(published)}) on a "
                    "GitHub runner and judge its report")
        ok, why = self.published_ok()
        if ok:
            return why + " (report exists)", dict(platforms=published)
        candidates = self.published_candidates()
        if candidates is None:
            raise R.StepFailed("published: a shipped wheel of a published platform is missing on this Mac "
                             "(linux-pack / macos-build)")
        out = self.published_out()
        if out.exists():
            # a failed attempt is kept beside the new one, never deleted
            out.rename(out.with_name(out.name + ".failed-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")))
        token = f"published-{self.version}-{self.commit[:12]}-{int(time.time())}"
        wf_ref = os.environ.get("MOJOLEARN_PUBLISHED_WORKFLOW_REF", "main")
        log = self.rel / "published-check.log"
        self.must(["gh", "workflow", "run", self.PUBLISHED_WORKFLOW, "--ref", wf_ref, "-f", f"version={self.version}",
                   "-f", "candidates=" + json.dumps(candidates, sort_keys=True), "-f", f"token={token}"],
                  what="gh workflow run " + self.PUBLISHED_WORKFLOW)
        run_id, url = self.xcc_find_run(token, workflow=self.PUBLISHED_WORKFLOW)
        self.say(f"  published-check run {url} (waiting; log {log})")
        rc, _ = self.gh("run", "watch", run_id, "--exit-status", "--interval", "30", log=log)
        got, _ = self.gh("run", "download", run_id, "-n", "published-check", "-D", out, log=log)
        ok, why = self.published_ok()
        if not ok:
            raise R.StepFailed(f"published did not pass (run exit {rc}, artifact download exit {got}): {why}; {url}")
        return f"{why}; {url}", dict(run=url, platforms=published)

    def have_published(self, rec):
        if self.args.publish != "pypi":
            return None
        ok, why = self.published_ok()
        return (why + " (report exists)") if ok else None
