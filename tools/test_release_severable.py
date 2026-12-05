"""A SEVERABLE release (2026-09-25), proved without a rental: the macOS and
Linux pipelines run at once and each publishes on its own gates; the shipped
source commit is pinned and the tooling runs from a newer checkout; a build
leg of an earlier freeze is taken only when its set identity and build
tooling are unchanged; the PASS
ledger (R2 stood in for by a dict); --status. Nothing here reaches a cloud or
the real evidence directory: the runner stands in for every process."""
import argparse
import hashlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
import zipfile
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import release  # noqa: E402
import release_ledger  # noqa: E402
import release_tooling  # noqa: E402

X = "a" * 40          # the earlier freeze
Y = "c" * 40          # this freeze
HEAD = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def args(**kw):
    base = dict(version="0.8.99", dry_run=False, publish=None, only="", redo="", build_backend="cpu-box",
                amd_expect_from="", smoke_gpu="", state_dir="", amd_build_provider=None, amd_provider="auto",
                smoke_via="rent", hopper_box="", smoke_branch="main",   # the rented route's mechanics; lq: test_release_lq_smoke.py
                cpu_column=False, status=False, refreeze=False, source_checkout="")
    base.update(kw)
    return argparse.Namespace(**base)


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Base(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._t.name)
        self._env = mock.patch.dict(os.environ, MOJOLEARN_RELEASE_CHECK_DIR=str(self.tmp / "release-check"),
                                    MOJOLEARN_EVIDENCE_ROOT=str(self.tmp / "evidence"),
                                    MOJOLEARN_RELEASE_LEDGER="off")
        self._env.start()
        self.spawned = []

    def tearDown(self):
        self._env.stop()
        self._t.cleanup()

    def release(self, commit=Y, **kw):
        def runner(cmd, env, log, detach=False):
            if detach:
                # Assertions must not print the real process's credentials.
                recorded_env = {k: v for k, v in env.items() if k.startswith(("MOJOLEARN_", "MOJO_", "MODULAR_"))
                                and not any(word in k for word in ("KEY", "TOKEN", "SECRET", "PASSWORD"))}
                self.spawned.append((cmd, recorded_env))
                return 999999          # not a live pid: the leg reads as finished once its exit file exists
            return 0
        r = release.Release(args(state_dir=str(self.tmp / "state"), **kw), runner=runner)
        r.state["commit"] = commit
        r.lines = []
        r.say = r.lines.append
        r.sleep = lambda s: None
        r.leg_env = lambda: {"MOJOLEARN_SOURCE_CHECKOUT": "/frozen/source"}
        r.packer_takes_legs = lambda: True
        # These fixtures exercise route/reuse mechanics with inert legacy
        # proofs. Actual compile admission is tested separately, without a
        # production exemption for these synthetic source revisions.
        r.begin_compile_requirements = lambda leg: {}
        return r


# ---------------------------------------------------------------- (a) two pipelines
class Pipelines(Base):
    """The scheduler with every step stood in for: a step records itself and
    fails where told to."""

    def staged(self, fail=(), gate=None, publish="pypi"):
        r = self.release(publish=publish)
        order, lock = [], threading.Lock()

        def make(step):
            def fn():
                with lock:
                    order.append(step)
                if gate and step in gate:
                    gate[step]()
                if step in fail:
                    raise release.StepFailed("boom " + step)
                if step.startswith("publish-"):
                    return "pypi via alpha-api-tag"
                if step in ("finish-line", "record"):
                    got = r.published_platforms()
                    return f"{step} for {','.join(got)}", dict(platforms=got)
                return "ok"
            return fn
        for step in release.Release.STEPS:
            setattr(r, "step_" + step.replace("-", "_"), make(step))
        return r, order

    # e1f7f8e24 (tools/RELEASE_CANDIDATE_GATE.md): the NVIDIA and AMD candidate gates run on
    # linux-pack's files "before any publication", the Mac's included. The pipelines still build
    # and check at once; a Linux failure now holds the Mac publish at the gates.
    def test_linux_failing_holds_every_publish_at_the_gates(self):
        r, order = self.staged(fail={"linux-wait"})
        self.assertEqual(r.go(), 1)
        self.assertIn("macos-smoke", order)       # the Mac pipeline still builds and smokes
        for later in ("linux-assemble", "linux-pack", "gpu-column-nvidia", "gpu-column-amd", "gate-nvidia",
                      "gate-amd", "publish-macos", "publish-core-linux", "publish-nvidia",
                      "publish-amd", "publish-meta-linux"):
            self.assertIn(later, r.STEPS)
            self.assertNotIn(later, order)
            self.assertFalse(r.recorded(later))
        self.assertEqual(r.recorded("finish-line")["platforms"], [])
        self.assertEqual(r.recorded("record")["platforms"], [])
        text = "\n".join(r.lines)
        self.assertIn("core-linux: FAILED at linux-wait: boom linux-wait", text)
        self.assertIn("macos: BLOCKED at", text)
        self.assertEqual(r.state["failures"]["linux-wait"]["error"], "boom linux-wait")

    def test_mac_failing_leaves_the_linux_publish_done(self):
        r, order = self.staged(fail={"macos-smoke"})
        self.assertEqual(r.go(), 1)
        for step in ("publish-core-linux", "publish-nvidia", "publish-amd", "publish-meta-linux"):
            self.assertTrue(r.recorded(step), step)
        self.assertFalse(r.recorded("publish-macos"))
        self.assertIn("gpu-column-nvidia", order)
        self.assertIn("gpu-column-amd", order)
        self.assertEqual(sorted(r.recorded("finish-line")["platforms"]), ["amd", "linux", "linux-meta", "nvidia"])
        text = "\n".join(r.lines)
        self.assertIn("macos: FAILED at macos-smoke", text)
        self.assertIn("core-linux: PUBLISHED", text)

    def test_the_mac_publish_waits_for_both_release_gates(self):
        r, order = self.staged()
        self.assertEqual(r.go(), 0)
        for gate in ("gate-nvidia", "gate-amd"):
            self.assertLess(order.index("linux-pack"), order.index(gate))
            self.assertLess(order.index(gate), order.index("publish-macos"))
            self.assertLess(order.index(gate), order.index("publish-core-linux"))
        self.assertEqual(sorted(r.recorded("finish-line")["platforms"]), ["amd", "linux", "linux-meta", "macos", "nvidia"])

    def test_a_rerun_resumes_only_what_is_not_done(self):
        r, _ = self.staged(fail={"linux-pack"})
        self.assertEqual(r.go(), 1)
        self.assertEqual(r.recorded("record")["platforms"], [])     # held at the gates (e1f7f8e24)
        self.assertFalse(r.recorded("publish-macos"))
        r2, order = self.staged()
        r2.state = r.state
        self.assertEqual(r2.go(), 0)
        self.assertIn("publish-macos", order, "the held Mac publish runs once the gates pass")
        self.assertNotIn("rehearsal", order)
        self.assertIn("linux-pack", order)
        # the finish line and the record run again for the newly published platforms
        self.assertIn("finish-line", order)
        self.assertEqual(sorted(r2.recorded("record")["platforms"]), ["amd", "linux", "linux-meta", "macos", "nvidia"])
        self.assertNotIn("linux-pack", r2.state.get("failures", {}))

    def test_without_publish_both_pipelines_are_held(self):
        r, order = self.staged(publish=None)
        for platform in ("core-linux", "nvidia", "amd", "meta-linux", "macos"):
            setattr(r, "step_publish_" + platform.replace("-", "_"),
                    lambda platform=platform: r.publish(platform, None, None))
        self.assertEqual(r.go(), 1)
        text = "\n".join(r.lines)
        # mojolearn-core publishes first: held, it holds every other Linux package
        self.assertIn("core-linux: HELD at publish-core-linux", text)
        self.assertIn("amd: HELD at publish-core-linux", text)
        # one NVIDIA wheel (2026-11-05): NVIDIA waits on the core directly, like AMD
        self.assertIn("nvidia: HELD at publish-core-linux", text)
        self.assertIn("macos: HELD at publish-macos", text)
        self.assertTrue(r.state["failures"]["publish-core-linux"]["held"])
        for step in ("publish-nvidia", "publish-amd", "publish-meta-linux"):
            self.assertFalse(r.recorded(step), "no vendor publishes before mojolearn-core")

    def test_the_pipelines_are_generic(self):
        for name, p in release.PIPELINES.items():
            self.assertEqual(set(p), {"builds", "checks", "publish", "platform"})
            for s in p["builds"] + p["checks"] + [p["publish"]]:
                self.assertIn(s, release.Release.STEPS)
        self.assertEqual(release.RESOURCE["macos-build"], "mac")
        # Andrew 2026-10-10: identity runs ONCE; a mismatch is a bug to fix, never a
        # reason to rerun. No release-check, macos-self-test or joint diff.
        self.assertEqual(release.NEEDS["gpu-column-nvidia"], ["linux-pack"])
        self.assertEqual(release.NEEDS["gpu-column-amd"], ["linux-pack"])
        # e1f7f8e24: every publish, the Mac's included, waits for both candidate gates
        # 2026-10-24: and for the Apple installed-wheel adapter smoke
        # 2026-11-06: and the TestPyPI rehearsal of its bytes, which needs both gates
        # 2026-12-04: and the full native checks of the frozen commit (release.NATIVE_CHECKS_STEP)
        self.assertEqual(release.NEEDS["publish-macos"], ["macos-smoke", "gate-apple", "gate-nvidia", "gate-amd",
                                                          release.NATIVE_CHECKS_STEP, release.REHEARSAL_STEP])
        self.assertEqual(release.NEEDS[release.REHEARSAL_STEP], ["gate-nvidia", "gate-amd",
                                                                 release.NATIVE_CHECKS_STEP])
        for gone in ("release-check", "macos-self-test", "linux-joint-diff"):
            self.assertNotIn(gone, release.Release.STEPS)


# ---------------------------------------------------------------- legs
def leg_tree(release_build, vendor, arch, commit, payload=b"x"):
    """A finished leg's release-build tree with a proof naming its one binary."""
    sets = release_build / "build" / "sets" / vendor / arch
    (sets / "host").mkdir(parents=True, exist_ok=True)
    so = sets / "identical" / "_mojolearn_gbdt.so"
    so.parent.mkdir(parents=True, exist_ok=True)
    so.write_bytes(payload)
    (sets / "host" / "_mojolearn_core_host.so").write_bytes(b"host")
    (release_build / "build" / "build-provenance.json").write_text(json.dumps(dict(
        complete=True, build_exit=0, source_commit=commit,
        extensions={f"mojolearn/{vendor}/{arch}/identical/_mojolearn_gbdt.so": sha(payload)})))
    return so


def plan(legs):
    return dict(schema="x", commit=Y, previous=None, rows=[], legs=list(legs), leg_reasons={},
                runtime=dict(decision="BUILD"))


def set_identity(vendor, arch, label):
    import release_reuse
    fields = dict(set=f"{vendor}/{arch}", bindings={"fixture": sha(label.encode())}, runtime=sha(b"runtime"))
    return dict(fields, digest=release_reuse.digest_of(fields))


class Legs(Base):
    def cpu_leg(self, r, name):
        (leg,) = [l for l in release.cpu_legs(r) if l.name == name]
        return leg

    def finished(self, leg, commit, rc=0):
        leg_tree(leg.release_build, leg.vendor, leg.arch, commit)
        leg.workdir.mkdir(parents=True, exist_ok=True)
        leg.exit_file.write_text(f"{rc}\n")
        leg.log.write_text("log")

    def test_rerun_after_one_leg_failure_relaunches_only_that_leg(self):
        r = self.release()
        r._plan = plan(["cuda-sm_89", "hip-gfx942"])  # sm_90a left the 0.8.37 legs (gpu_plugins.py)
        for name in ("hip-gfx942",):
            self.finished(self.cpu_leg(r, name), Y)
        bad = self.cpu_leg(r, "cuda-sm_89")
        bad.out_dir.mkdir(parents=True)
        bad.workdir.mkdir(parents=True, exist_ok=True)
        bad.exit_file.write_text("1\n")
        bad.log.write_text("boom")
        r.step_linux_builds()
        self.assertEqual(len(self.spawned), 1, self.spawned)
        self.assertIn("--archs sm_89", self.spawned[0][0][2])
        self.assertEqual(len(list(bad.workdir.glob("cuda-sm_89.log.failed-*"))), 1)
        self.assertIn("  hip-gfx942: already done at this freeze", r.lines)
        # the relaunched leg names both commits
        prov = json.loads(bad.provenance_file.read_text())
        self.assertEqual(prov["source_commit"], Y)
        self.assertEqual(prov["tooling_commit"], HEAD)
        self.assertIn("tooling_digest", prov)
        self.assertIn("--archs", prov["command"])

    def setup_earlier_freeze(self, name, vendor, arch, digest, tooling="T" * 64, payload=b"x"):
        old = self.tmp / "state" / X[:12] / "legs"
        rb, out = release.leg_layout(old, "cpu-box", name)
        leg_tree(rb, vendor, arch, X, payload)
        old.mkdir(parents=True, exist_ok=True)
        (old / f"{name}.exit").write_text("0\n")
        (old / f"{name}.provenance.json").write_text(json.dumps(dict(
            leg=name, vendor=vendor, arch=arch, source_commit=X, tooling_commit="1" * 40, tooling_digest=tooling,
            overlay=None, set_identity=set_identity(vendor, arch, digest), release_build=str(rb), out_dir=str(out),
            exit_file=str(old / f"{name}.exit"))))
        return rb

    def identities(self, r, table, tooling="T" * 64):
        r.set_identity = lambda vendor, arch: set_identity(vendor, arch, table[f"{vendor}-{arch}"]) if f"{vendor}-{arch}" in table else None
        r.tooling = lambda: dict(commit=HEAD, digest=tooling, dirty=[], files={})

    def test_an_unchanged_set_takes_its_completed_leg_and_a_changed_one_rebuilds(self):
        self.setup_earlier_freeze("cuda-sm_89", "cuda", "sm_89", "D90")
        self.setup_earlier_freeze("hip-gfx942", "hip", "gfx942", "DHIP-OLD")
        r = self.release()
        r._plan = plan(["cuda-sm_89", "hip-gfx942"])
        self.identities(r, {"cuda-sm_89": "D90", "hip-gfx942": "DHIP-NEW"})
        result = r.step_linux_builds()
        self.assertEqual(len(self.spawned), 1)
        self.assertIn("--archs gfx942", self.spawned[0][0][2])
        self.assertIn("taken from an earlier freeze: cuda-sm_89", result)
        doc = json.loads(r.admission_path("cuda-sm_89").read_text())
        self.assertEqual((doc["built_from"], doc["admitted_for"]), (X, Y))
        self.assertIn("set identity", doc["because"])
        self.assertEqual(doc["set_identity_digest"], set_identity("cuda", "sm_89", "D90")["digest"])
        self.assertTrue(any("TAKEN, not launched: built from aaaaaaaaaaaa" in l for l in r.lines), r.lines)
        self.assertTrue(any("hip-gfx942" in l and "set identity differs" in l for l in r.lines), r.lines)
        self.assertEqual(set(r.admitted_legs()), {"cuda-sm_89"})
        # linux-wait does not wait for a taken leg, and the pack gives no proof for it
        self.assertEqual([l.name for l in r.reused_leg_objects()], ["cuda-sm_89"])
        origin = r.leg_origin(doc)
        for k in ("source_commit", "leg", "proof_sha256", "admitted_for", "set_identity_digest", "tooling_digest"):
            self.assertTrue(origin[k], k)

    def test_changed_tooling_or_moved_bytes_rebuild(self):
        rb = self.setup_earlier_freeze("cuda-sm_89", "cuda", "sm_89", "D90")
        r = self.release()
        r._plan = plan(["cuda-sm_89"])
        self.identities(r, {"cuda-sm_89": "D90"}, tooling="U" * 64)
        r.step_linux_builds()
        self.assertEqual(len(self.spawned), 1, "different build tooling: rebuilt")
        self.assertTrue(any("build tooling differs" in l for l in r.lines), r.lines)

        self.spawned.clear()
        r = self.release()
        r._plan = plan(["cuda-sm_89"])
        self.identities(r, {"cuda-sm_89": "D90"})
        (rb / "build" / "sets" / "cuda" / "sm_89" / "identical" / "_mojolearn_gbdt.so").write_bytes(b"moved")
        r.step_linux_builds()
        self.assertEqual(len(self.spawned), 1, "a byte that is not the proof's: rebuilt")
        self.assertTrue(any("not the proof's bytes" in l for l in r.lines), r.lines)

        self.spawned.clear()
        r = self.release()
        r._plan = plan(["cuda-sm_89"])
        self.identities(r, {"cuda-sm_89": "D90"})
        r.tooling = lambda: dict(commit=HEAD, digest=None, dirty=["tools/gemm_remote_leg.sh"], files={})
        r.step_linux_builds()
        self.assertEqual(len(self.spawned), 1, "uncommitted tooling: nothing is taken")

    def test_a_source_whose_packer_predates_leg_origins_rebuilds(self):
        self.setup_earlier_freeze("cuda-sm_89", "cuda", "sm_89", "D90")
        r = self.release()
        r._plan = plan(["cuda-sm_89"])
        self.identities(r, {"cuda-sm_89": "D90"})
        del r.packer_takes_legs
        with mock.patch.object(release, "file_at", return_value="def load_reuse(): pass\n"):
            r.step_linux_builds()
        self.assertEqual(len(self.spawned), 1)
        self.assertTrue(any("packer predates" in l for l in r.lines), r.lines)
        with mock.patch.object(release, "file_at", return_value="LEG_ORIGIN_KEYS = ()\n"):
            self.assertTrue(r.packer_takes_legs())

    def test_an_unreadable_set_identity_rebuilds(self):
        self.setup_earlier_freeze("cuda-sm_89", "cuda", "sm_89", "D90")
        r = self.release()
        r._plan = plan(["cuda-sm_89"])
        self.identities(r, {})
        r.step_linux_builds()
        self.assertEqual(len(self.spawned), 1)

    def test_the_ledger_finds_a_leg_of_another_version_and_records_a_built_one(self):
        # the leg lives outside this version's directory; only the ledger knows it
        rb = self.tmp / "elsewhere" / "cuda-sm_89" / "cuda-sm_89" / "release-build"
        leg_tree(rb, "cuda", "sm_89", X)
        (self.tmp / "elsewhere" / "cuda-sm_89.exit").write_text("0\n")
        r = self.release()
        r._plan = plan(["cuda-sm_89"])
        self.identities(r, {"cuda-sm_89": "D89"})
        ident = set_identity("cuda", "sm_89", "D89")
        r.ledger().put(release_ledger.build_key("cuda", "sm_89", ident["digest"], "T" * 64), dict(
            verdict="PASS", provenance=dict(leg="cuda-sm_89", source_commit=X, tooling_digest="T" * 64,
                                            set_identity=ident, release_build=str(rb),
                                            out_dir=str(rb.parent), exit_file=str(self.tmp / "elsewhere" / "cuda-sm_89.exit"))))
        r.step_linux_builds()
        self.assertEqual(self.spawned, [])
        self.assertIn("ledger build/cuda-sm_89/" + ident["digest"] + "/", r.admitted_leg("cuda-sm_89")["provenance"])

        # a leg built at this freeze goes into the ledger keyed by what it built, with both commits
        leg = self.cpu_leg(r, "cuda-sm_89")
        self.finished(leg, Y)
        ident = set_identity("cuda", "sm_89", "D90")
        leg.provenance_file.write_text(json.dumps(dict(set_identity=ident, tooling_digest="T" * 64,
                                                       tooling_commit=HEAD, source_commit=Y)))
        r.record_leg(leg)
        (entry,) = r.ledger().find("build/cuda-sm_89/" + ident["digest"] + "/")
        self.assertEqual((entry["source_commit"], entry["tooling_commit"], entry["verdict"]), (Y, HEAD, "PASS"))


# ---------------------------------------------------------------- (e) --status
class Status(Base):
    def test_status_reports_and_writes_nothing(self):
        r = self.release()
        r.state["steps"] = {s: dict(done=True, commit=Y, at="2026-09-25T10:00:00Z", result="ok")
                            for s in ("freeze-version", "freeze-changelog", "freeze-docs-facts", "freeze-commit",
                                      "rehearsal", "reuse-plan", "linux-builds", "macos-build")}
        r.state["failures"] = {"macos-smoke": dict(at="2026-09-25T11:00:00Z", commit=Y, error="smoke exited 1; log L",
                                                   held=False)}
        r.save()
        release.write_json(r.plan_path, plan(["cuda-sm_89", "hip-gfx942"]))
        legs = r.rel / "legs"
        # 0.8.37: two legs (sm_90a left, gpu_plugins.py): one failed, one running
        legs.mkdir(parents=True, exist_ok=True)
        (legs / "cuda-sm_89.exit").write_text("1\n")
        (legs / "cuda-sm_89.log").write_text("boom")
        (legs / "hip-gfx942.pid").write_text(str(os.getpid()))
        before = sorted((p.relative_to(self.tmp).as_posix(), p.stat().st_mtime_ns) for p in self.tmp.rglob("*"))
        st = release.Release(args(state_dir=str(self.tmp / "state"), status=True))
        st.lines = []
        st.say = st.lines.append
        self.assertEqual(st.go(), 0)
        after = sorted((p.relative_to(self.tmp).as_posix(), p.stat().st_mtime_ns) for p in self.tmp.rglob("*"))
        self.assertEqual(before, after, "--status wrote something")
        text = "\n".join(st.lines)
        self.assertIn("source commit " + Y, text)
        for title in ("-- common", "-- macos pipeline", "-- core-linux pipeline", "-- nvidia pipeline",
                      "-- amd pipeline", "-- meta-linux pipeline", "-- finish"):
            self.assertIn(title, text)
        self.assertRegex(text, r"macos-smoke +failed +2026-09-25T11:00:00Z: smoke exited 1; log L")
        self.assertIn("rerun: run it again", text)
        self.assertRegex(text, r"cuda-sm_89 +failed +exit 1, log .*legs/cuda-sm_89.log")
        self.assertIn("rerun: relaunch it", text)
        self.assertRegex(text, r"hip-gfx942 +running +pid ")
        self.assertRegex(text, r"nvidia +owed +no final Linux wheel yet")
        self.assertIn("== macos: failed at macos-smoke, core-linux: owed, nvidia: owed, amd: owed, meta-linux: owed", text)
        self.assertIn("a rerun would:", text)

    def test_the_flag_parses_alone(self):
        with mock.patch.object(release.Release, "go", lambda self: self.args):
            self.assertTrue(release.main(["0.8.99", "--status"]).status)
            self.assertTrue(release.main(["0.8.99", "--refreeze"]).refreeze)
        with self.assertRaises(SystemExit):
            release.main(["0.8.99", "--status", "--dry-run"])


# ---------------------------------------------------------------- source and tooling
class SourceAndTooling(Base):
    def test_a_tooling_commit_after_freeze_does_not_refreeze_or_discard_legs(self):
        r = self.release(commit=X)
        r.state["steps"]["linux-builds"] = dict(done=True, commit=X, at="t", result="3 legs")
        leg = release.cpu_legs(r)[0]
        leg_tree(leg.release_build, leg.vendor, leg.arch, X)
        leg.workdir.mkdir(parents=True, exist_ok=True)
        leg.exit_file.write_text("0\n")
        with mock.patch.object(release, "git", return_value="b" * 40):
            result = r.step_freeze_commit()
        self.assertIn("source pinned at " + X, result)
        self.assertIn("tooling runs from HEAD bbbbbbbbbbbb", result)
        self.assertEqual(r.state["commit"], X)
        self.assertTrue(r.recorded("linux-builds"))
        self.assertEqual(release.launch_detached(r, [leg]), 0)
        self.assertEqual(self.spawned, [])

    def test_frozen_source_is_checked_not_edited(self):
        version = release.re.search(r'__version__ = "([^"]*)"',
                                    (ROOT / "bindings/mojolearn/_version.py").read_text()).group(1)
        r = release.Release(args(state_dir=str(self.tmp / "state"), version=version))
        r.state["commit"] = HEAD
        r.say = lambda m: None
        self.assertIn(f"says {version}", r.step_freeze_version())
        # A development HEAD may correctly be marked unreleased. Supply a
        # published frozen-source document without editing the working tree.
        with mock.patch.object(release, "file_at", return_value=f"## {version} (published 2026-10-04)\n"):
            self.assertIn("frozen source", r.step_freeze_changelog())
        with mock.patch.object(release, "file_at", return_value=f"## {version} (unreleased 2026-10-04)\n"):
            with self.assertRaises(release.StepFailed):
                r.step_freeze_changelog()
        self.assertIn("part of the frozen source", r.step_freeze_docs_facts())
        r.args.version = r.version = "9.9.9"
        with self.assertRaises(release.StepFailed):
            r.step_freeze_version()

    def test_refreeze_is_refused_once_a_wheel_is_published(self):
        r = self.release(commit=X, refreeze=True)
        r.state["steps"]["publish-macos"] = dict(done=True, commit=X, at="t", result="pypi")
        with mock.patch.object(release, "git", return_value="b" * 40):
            with self.assertRaises(release.StepFailed) as cm:
                r.step_freeze_commit()
        self.assertIn("already published", str(cm.exception))

    def test_refreeze_is_refused_when_only_a_native_payload_published(self):
        for profile in ("nvidia", "amd"):
            with self.subTest(profile=profile):
                r = self.release(commit=X, refreeze=True)
                r.state["steps"] = {"publish-" + profile: dict(done=True, commit=X, at="t", result="pypi")}
                with mock.patch.object(release, "git", return_value=Y):
                    with self.assertRaisesRegex(release.StepFailed, "already published"):
                        r.step_freeze_commit()
                self.assertEqual(r.state["commit"], X)

    def test_resume_does_not_dispatch_an_already_published_native_payload(self):
        for profile in ("nvidia", "amd"):
            with self.subTest(profile=profile):
                r = self.release(commit=X)
                step = "publish-" + profile
                r.state["steps"] = {step: dict(done=True, commit=X, at="t", result="pypi")}
                dispatch = mock.Mock(side_effect=AssertionError("must not dispatch twice"))
                setattr(r, "step_" + step.replace("-", "_"), dispatch)
                self.assertEqual(r.run_step(step), "done")
                dispatch.assert_not_called()

    def test_finish_record_is_invalidated_by_a_new_payload_publication(self):
        r = self.release(commit=X)
        r.state["steps"] = {"publish-nvidia": dict(done=True, commit=X, at="t", result="pypi")}
        receipt = dict(platforms=["nvidia"])
        self.assertTrue(r.skip_recorded("finish-line", receipt))
        self.assertTrue(r.skip_recorded("record", receipt))
        r.state["steps"]["publish-amd"] = dict(done=True, commit=X, at="t", result="pypi")
        self.assertFalse(r.skip_recorded("finish-line", receipt))
        self.assertFalse(r.skip_recorded("record", receipt))
        for step in ("publish-core-linux", "publish-nvidia", "publish-amd", "publish-meta-linux"):
            self.assertIn(step, release.AFTER["finish-line"])

    @mock.patch("release_requirement_receipts.validate_producer_receipt", return_value=[])
    @mock.patch("release_requirements.producer_admission_available", return_value=True)
    def test_publish_ships_the_frozen_source_from_the_tooling_checkout(self, available_producer, producer_admission):
        # This controller fixture uses a synthetic requirement. Actual producer
        # schemas/admission are exercised independently by their receipt tests.
        r = self.release(commit=Y, publish="pypi")
        calls = []
        r.runner = lambda cmd, env, log, detach=False: calls.append((cmd, env)) or 0
        whl = r.rel / "macos" / "mojolearn-0.8.99-py3-none-macosx_11_0_arm64.whl"
        whl.parent.mkdir(parents=True)
        with zipfile.ZipFile(whl, "w") as z:
            z.writestr("mojolearn/identity_columns/COMMIT", Y + "\n")
        r.on_pypi = lambda w: False
        # the bundled-table gate is macos-smoke's own receipt (its self-test job)
        receipt = r.rel / "smoke-macos" / "results.json"
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps(dict(status="PASSED", scope="expanded", source_commit=Y,
                                          wheel_sha256=release.sha256(whl))))
        r.apple_adapters_ok = lambda: (True, "PASSED")  # the Apple adapter gate (tested in test_adapter_gate.py)
        # 2026-11-06: the TestPyPI rehearsal passed for these bytes (tools/test_release_testpypi_rehearsal.py)
        r.state["steps"][release.REHEARSAL_STEP] = dict(done=True, commit=Y, at="t",
                                                         wheels={"macos": release.sha256(whl)})
        # e1f7f8e24: publication requires both candidate gates
        r.gate_ok = lambda vendor: (False, "no gate report")
        with self.assertRaisesRegex(release.StepFailed, "publication requires both candidate gates"):
            r.step_publish_macos()
        self.assertEqual(calls, [])
        r.gate_ok = lambda vendor: (True, "")
        # Candidate gates alone no longer establish whole-release readiness.
        import release_requirements as requirements
        inputs = {"artifact": release.sha256(whl)}
        declaration = dict(schema=requirements.SCHEMA, version=r.version, source_revision=Y,
                           requirements={"qualification": dict(source_revision=Y, inputs=inputs,
                           fingerprint=requirements.digest(inputs), scope="fixture", coverage=["fixture"],
                           kind="source", stage="pre", missing_inputs=[], required=True)})
        r.readiness_manifest = lambda: declaration
        with self.assertRaisesRegex(release.StepFailed, "requirements ledger blocks publication"):
            r.step_publish_macos()
        self.assertEqual(calls, [])
        run = r.readiness().begin("qualification")
        from test_release_requirements import receipt_for
        producer_receipt = receipt_for(r.readiness(), run, receipt)
        r.readiness().record(run, "passed", [receipt], "fixture qualification", 0, 1, 1, receipt=producer_receipt)
        out = r.step_publish_macos()
        (cmd, env), = calls
        self.assertEqual(cmd[:2], ["bash", "bindings/pypi/release_linux_publish.sh"])
        self.assertEqual(env["MOJOLEARN_ARTIFACT_SOURCE_COMMIT"], Y)
        self.assertEqual(env["MOJOLEARN_REQUIREMENTS_LEDGER"], str(r.readiness().path))
        self.assertIn(f"source {Y[:12]}, tooling {HEAD[:12]}", out)
        with zipfile.ZipFile(whl, "w") as z:
            z.writestr("mojolearn/identity_columns/COMMIT", X + "\n")
        with self.assertRaises(release.StepFailed):
            r.step_publish_macos()

    def test_the_overlay_refuses_source_inventory_files(self):
        for rel in ("bindings/build.sh", "k.mojo", "bindings/linux/build_sets.sh", "bindings/mojolearn/_backend.py",
                    "tokenizer/tools/gen.py", "pixi.lock", "pixi.toml", "tools/linux_surface_qualification.sh",
                    "../etc/passwd"):
            with self.assertRaises(release_tooling.OverlayRefused, msg=rel):
                release_tooling.overlay_manifest(ROOT, HEAD, HEAD, files=[rel])
        for rel in release_tooling.BOX_OVERLAY:
            self.assertIsNone(release_tooling.refused(rel), rel)
        self.assertEqual(release_tooling.overlay_manifest(ROOT, HEAD, HEAD)["files"], {})

    def test_the_overlay_carries_only_changed_tooling_bytes(self):
        repo = self.tmp / "repo"
        env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
                   GIT_COMMITTER_EMAIL="t@t")
        for rel in release_tooling.BOX_OVERLAY:
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (repo / rel).write_text("v1 " + rel + "\n")
        subprocess.run(["git", "init", "-q", str(repo)], check=True, env=env)
        subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, env=env)
        subprocess.run(["git", "-C", str(repo), "commit", "-qm", "source"], check=True, env=env)
        src = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        (repo / "tools/amd_serial_guard.py").write_text("v2 guard\n")
        subprocess.run(["git", "-C", str(repo), "commit", "-qam", "tooling fix"], check=True, env=env)
        tool = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        (repo / "tools/amd_serial_guard.py").write_text("uncommitted\n")    # never shipped
        m = release_tooling.overlay_manifest(repo, tool, src)
        self.assertEqual(list(m["files"]), ["tools/amd_serial_guard.py"])
        self.assertEqual(m["files"]["tools/amd_serial_guard.py"]["tooling_sha256"], sha(b"v2 guard\n"))
        self.assertEqual(release_tooling.effective_builders(m), {})
        tgz, digest = release_tooling.write_overlay(repo, m, self.tmp / "ov")
        self.assertEqual(digest, release.sha256(tgz))
        with tarfile.open(tgz) as t:
            self.assertEqual(t.getnames(), ["tools/amd_serial_guard.py"])
            self.assertEqual(t.extractfile("tools/amd_serial_guard.py").read(), b"v2 guard\n")
        again, digest2 = release_tooling.write_overlay(repo, m, self.tmp / "ov2")
        self.assertEqual(digest, digest2, "the same overlay makes the same bytes")
        # a builder in the overlay enters the binding identities with the bytes that run
        (repo / "tools/release061_remote_build.sh").write_text("v2 build\n")
        subprocess.run(["git", "-C", str(repo), "commit", "-qam", "builder fix"], check=True, env=env)
        tool2 = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        m2 = release_tooling.overlay_manifest(repo, tool2, src)
        self.assertEqual(release_tooling.effective_builders(m2),
                         {"tools/release061_remote_build.sh": sha(b"v2 build\n")})

    def test_the_box_applies_and_verifies_the_overlay(self):
        """tools/route_overlay_lib.sh end to end, with this machine as the box."""
        box = self.tmp / "box" / "mojolearn"
        (box / "tools").mkdir(parents=True)
        (box / "tools/amd_serial_guard.py").write_text("source copy\n")

        def tarball(members):
            raw = io.BytesIO()
            with tarfile.open(fileobj=raw, mode="w:gz") as t:
                for name, data in members.items():
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    t.addfile(info, io.BytesIO(data))
            p = self.tmp / f"ov{len(list(self.tmp.glob('ov*.tgz')))}.tgz"
            p.write_bytes(raw.getvalue())
            return p
        good = tarball({"tools/amd_serial_guard.py": b"tooling copy\n"})
        lib = ROOT / "tools" / "route_overlay_lib.sh"
        script = (f'. "{lib}"; ro_prepare "$1" "$2" "$3" || exit 3; '
                  f'bash -c "$(ro_remote_cmd "$4")" < "$1" > "$3/route-overlay.txt" || exit 4; '
                  f'ro_verify "$3/route-overlay.txt" || exit 5; cat "$3/route-overlay.txt"')
        scratch = self.tmp / "scratch"
        scratch.mkdir()
        p = subprocess.run(["bash", "-c", script, "x", str(good), release.sha256(good), str(scratch), str(box)],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual((box / "tools/amd_serial_guard.py").read_text(), "tooling copy\n")
        self.assertIn("before tools/amd_serial_guard.py " + sha(b"source copy\n"), p.stdout)
        self.assertIn("after tools/amd_serial_guard.py " + sha(b"tooling copy\n"), p.stdout)
        self.assertIn("overlay_sha256=" + release.sha256(good), p.stdout)
        for bad, why in ((tarball({"bindings/build_x.sh": b"x"}), "source inventory"),
                         (tarball({"core/k.mojo": b"x"}), "source inventory"),
                         (tarball({"bindings/mojolearn/a.py": b"x"}), "source inventory")):
            p = subprocess.run(["bash", "-c", script, "x", str(bad), release.sha256(bad), str(scratch), str(box)],
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 3, p.stdout)
            self.assertIn(why, p.stdout)
        p = subprocess.run(["bash", "-c", script, "x", str(good), "0" * 64, str(scratch), str(box)],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 3, "a tarball that is not the recorded one is refused")

    def test_linux_wait_refuses_a_leg_whose_overlay_was_not_applied(self):
        r = self.release()
        r._plan = plan(["cuda-sm_89"])
        (leg,) = [l for l in release.cpu_legs(r) if l.name == "cuda-sm_89"]
        leg_tree(leg.release_build, "cuda", "sm_89", Y)
        leg.workdir.mkdir(parents=True, exist_ok=True)
        leg.exit_file.write_text("0\n")
        leg.pid_file.write_text("999999")
        leg.provenance_file.write_text(json.dumps(dict(overlay=dict(files={
            "tools/amd_serial_guard.py": dict(tooling_sha256="f" * 64)}))))
        with self.assertRaises(release.StepFailed) as cm:
            r.step_linux_wait()
        self.assertIn("route-overlay.txt", str(cm.exception))
        leg.out_dir.mkdir(parents=True, exist_ok=True)
        (leg.out_dir / "route-overlay.txt").write_text("after tools/amd_serial_guard.py " + "f" * 64 + "\n")
        self.assertIn("all legs built", r.step_linux_wait())


# ---------------------------------------------------------------- the ledger
class FakeR2:
    def __init__(self):
        self.objects, self.fail = {}, False

    def _check(self):
        if self.fail:
            raise OSError("R2 is down")

    def get(self, key):
        self._check()
        return self.objects.get(key)

    def put(self, key, body):
        self._check()
        self.objects[key] = body

    def list(self, prefix):
        self._check()
        return [k for k in self.objects if k.startswith(prefix)]


class Ledger(unittest.TestCase):
    def test_once_remote_mirror_and_outage(self):
        with tempfile.TemporaryDirectory() as d:
            r2 = FakeR2()
            led = release_ledger.Ledger(pathlib.Path(d) / "a", r2)
            key = release_ledger.column_key("hip", "w" * 64, "s" * 64)
            led.put(key, dict(verdict="PASS", source_commit=X, tooling_commit=HEAD))
            self.assertIn(release_ledger.PREFIX + key, r2.objects)
            led.put(key, dict(verdict="PASS", source_commit=Y))
            self.assertEqual(json.loads(r2.objects[release_ledger.PREFIX + key])["source_commit"], X, "recorded once")
            # another machine: only R2 knows it; a read fills its mirror
            other = release_ledger.Ledger(pathlib.Path(d) / "b", r2)
            self.assertEqual(other.get(key)["source_commit"], X)
            self.assertTrue((pathlib.Path(d) / "b" / key).is_file())
            self.assertEqual([e["key"] for e in other.find("column/hip/")], [key])
            # an outage never raises; it costs a rerun
            r2.fail = True
            third = release_ledger.Ledger(pathlib.Path(d) / "c", r2)
            self.assertIsNone(third.get(key))
            third.put(release_ledger.apple_key(Y), dict(verdict="PASS"))
            self.assertTrue(third.errors)

    def test_credentials_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "r2"
            p.write_text("export R2_ACCOUNT_ID=acct\nR2_ACCESS_KEY_ID='key'\nR2_SECRET_ACCESS_KEY=\"s\"\nR2_BUCKET=mojolearn-data\n")
            self.assertEqual(release_ledger.read_creds(p)["R2_BUCKET"], "mojolearn-data")
            p.write_text("R2_BUCKET=x\n")
            self.assertIsNone(release_ledger.read_creds(p))

    def test_tests_and_dry_runs_never_reach_r2(self):
        with tempfile.TemporaryDirectory() as d:
            r = release.Release(args(state_dir=d, dry_run=True))
            self.assertIsNone(r.ledger().client)
            with mock.patch.dict(os.environ, MOJOLEARN_EVIDENCE_ROOT=d):
                r = release.Release(args(), runner=lambda *a, **k: 0)
                self.assertIsNone(r.ledger().client)


if __name__ == "__main__":
    unittest.main()
