# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn
"""tools/release.py candidate (tools/release_candidate.py) and the pieces it adds to the release's own code: the local
version, the define spelling, the define-aware reuse plan, the packer's candidate _version.py, and the step selection
(the five build/pack steps, never a freeze step). No network, no git remote, no build."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS.parent / "packaging" / "linux"))
import release  # noqa: E402
import release_candidate as RC  # noqa: E402
import release_github_build as G  # noqa: E402
import release_reuse  # noqa: E402

SHA = "0123456789abcdef0123456789abcdef01234567"


class Version(unittest.TestCase):
    def test_local_version(self):
        self.assertEqual(RC.candidate_version("0.8.67", SHA, ""), "0.8.67.dev0+0123456789ab")
        self.assertEqual(RC.candidate_version("0.8.67", SHA, "d1a2b3c4d"), "0.8.67.dev0+0123456789ab.d1a2b3c4d")
        self.assertEqual(RC.candidate_version("0.9.0", SHA, ""), "0.9.0.dev0+0123456789ab")
        self.assertEqual(RC.candidate_version("0.9.0", SHA, "small.mlp"), "0.9.0.dev0+0123456789ab.small.mlp")
        # the declared next release (NEXT_RELEASE) while the committed version is older, then one patch on
        self.assertEqual(RC.NEXT_RELEASE, "0.9.0")
        self.assertEqual(RC.next_version("0.8.66"), "0.9.0")
        self.assertEqual(RC.next_version("0.9.0"), "0.9.1")
        self.assertEqual(RC.next_version("0.8.66", declared=""), "0.8.67")
        self.assertEqual(RC.next_version("0.10.0", declared="0.9.0"), "0.10.1")
        with self.assertRaises(SystemExit):
            RC.next_version("0.8.66rc1")

    def test_label_from_defines(self):
        self.assertEqual(RC.default_label(""), "")
        a = RC.default_label("MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS=192")
        self.assertRegex(a, r"^d[0-9a-f]{8}$")
        self.assertNotEqual(a, RC.default_label("MOJOLEARN_IDN_GEMM_SPLIT_MIN_LEAVES=8"))

    def test_packer_accepts_only_local_versions(self):
        import pack_wheel as P
        self.assertTrue(P.LOCAL_VERSION_RE.fullmatch("0.8.67.dev0+0123456789ab"))
        self.assertTrue(P.LOCAL_VERSION_RE.fullmatch("0.8.67.dev0+0123456789ab.em1"))
        self.assertTrue(P.LOCAL_VERSION_RE.fullmatch("0.9.0.dev0+0123456789ab"))
        self.assertTrue(P.LOCAL_VERSION_RE.fullmatch("0.9.0.dev0+0123456789ab.small.mlp.generic"))
        for bad in ("0.8.67", "0.8.67.dev0", "0.8.67.dev0+0123456789ab.em-1", "0.8.67.dev0+0123"):
            self.assertIsNone(P.LOCAL_VERSION_RE.fullmatch(bad), bad)
        text = '# header\n__version__ = "0.8.66"\n'
        self.assertEqual(P.candidate_version_py(text, "0.8.66", "0.8.67.dev0+0123456789ab"),
                         b'# header\n__version__ = "0.8.67.dev0+0123456789ab"\n')
        with self.assertRaises(SystemExit):
            P.candidate_version_py(text, "0.8.65", "0.8.67.dev0+0123456789ab")
        self.assertEqual(P.candidate_version_py(text, "0.8.66", "0.9.0.dev0+0123456789ab"),
                         b'# header\n__version__ = "0.9.0.dev0+0123456789ab"\n')


class Defines(unittest.TestCase):
    def test_spellings(self):
        self.assertEqual(G.normalize_defines(""), "")
        self.assertEqual(G.normalize_defines("-D B=2 -D A=1"), "A=1,B=2")
        self.assertEqual(G.normalize_defines("B=2,A"), "A,B=2")
        for bad in ("-D", "A=1 B=2", "-DA=1", "A=1,A=2", "1A=2"):
            with self.assertRaises(SystemExit, msg=bad):
                G.normalize_defines(bad)

    def test_plan_builds_only_the_readers(self):
        b1 = SimpleNamespace(script="build_mixture.sh")
        b2 = SimpleNamespace(script="build_ols.sh")
        rows = [dict(target=release_reuse.LINUX, decision="REUSE", reason="unchanged", reuse_from={}),
                dict(target=release_reuse.LINUX, decision="REUSE", reason="unchanged", reuse_from={})]
        facts = dict(closures={"build_mixture.sh": dict(sources=["mixture/em.mojo"]),
                               "build_ols.sh": dict(sources=["linear/ols.mojo"])})
        moved = release_reuse.apply_defines(rows, [(b1, None), (b2, None)], facts, {"mixture/em.mojo"},
                                            ["MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS"])
        self.assertEqual(moved, [rows[0]])
        self.assertEqual(rows[0]["decision"], "BUILD")
        self.assertIsNone(rows[0]["reuse_from"])
        self.assertEqual(rows[1]["decision"], "REUSE")


class Steps(unittest.TestCase):
    def test_candidate_steps_are_release_steps_and_never_freeze(self):
        names = [s for s, _, _, _ in release.STEP_TABLE]
        self.assertEqual([s for s in names if s in RC.STEPS], list(RC.STEPS))
        never = {"freeze-version", "freeze-changelog", "freeze-docs-facts", "freeze-commit", "identity-at-freeze",
                 "rehearsal", "readiness", "cross-compile"} | set(release.PUBLISH_STEPS)
        self.assertFalse(never & set(RC.STEPS))
        # every need of a selected step is selected or skipped, never one that a candidate must run first
        needs = {s: n for s, _, n, _ in release.STEP_TABLE}
        for step in RC.STEPS:
            for need in needs[step]:
                self.assertTrue(need in RC.STEPS or need in never, (step, need))

    def test_parser_takes_the_candidate_argv(self):
        args = release.release_parser().parse_args(
            ["0.8.67.dev0+0123456789ab", "--only", ",".join(RC.STEPS), "--state-dir", "/x", "--source-checkout", "/y",
             "--build-backend", "github", "--identity-on-wheels"])
        self.assertEqual(args.only.split(","), list(RC.STEPS))
        self.assertTrue(args.identity_on_wheels)
        self.assertFalse(args.rebuild_all)           # family reuse, the default; ledger_on() is False under the option
        self.assertFalse(hasattr(args, "reuse_unchanged"))

    def test_github_leg_carries_defines_and_ref(self):
        ctx = SimpleNamespace(rel=Path("/w/c"), commit=SHA, args=SimpleNamespace(
            build_backend="github", candidate_defines="A=1", candidate_ref="integ/x"))
        legs = release.github_legs(ctx)
        self.assertTrue(legs)
        for leg in legs:
            self.assertIn("--defines", leg.command)
            self.assertEqual(leg.command[leg.command.index("--defines") + 1], "A=1")
            self.assertEqual(leg.command[leg.command.index("--ref") + 1], "integ/x")
        plain = release.github_legs(SimpleNamespace(rel=Path("/w/c"), commit=SHA, args=SimpleNamespace()))
        self.assertTrue(all("--defines" not in l.command and "--ref" not in l.command for l in plain))


class Targets(unittest.TestCase):
    """--targets (release_reuse.scope_linux_sets): the NVIDIA-only measurement build plans, launches and packs only
    the cuda sets; a vendor is whole (the nvidia wheel does not import without its PTX slot); a release refuses it."""

    def tearDown(self):
        release_reuse.scope_linux_sets("")

    def test_nvidia_only(self):
        self.assertEqual(release_reuse.scope_linux_sets("sm_80,sm_89"), (("cuda", "sm_89"), ("cuda", "sm_80")))
        self.assertEqual(release_reuse.scoped_wheels(), ["nvidia"])
        legs = release.github_legs(SimpleNamespace(rel=Path("/w/c"), commit=SHA, args=SimpleNamespace()))
        self.assertEqual([l.name for l in legs], ["cuda-sm_89", "cuda-sm_80"])
        self.assertEqual(release.scoped_sets(), ["cuda/sm_89", "cuda/sm_80"])
        r = SimpleNamespace(split_packages=release.Release.split_packages)
        self.assertEqual(release.Release.split_packages(r), ["linux", "nvidia"])
        names = {(b.vendor, b.arch) for b in release_reuse.bindings(release_reuse.LINUX) if b.tier != "host"}
        self.assertEqual(names, {("cuda", "sm_89"), ("cuda", "sm_80")})

    def test_default_is_every_set(self):
        self.assertEqual(release_reuse.scope_linux_sets(""), release_reuse.ALL_LINUX_SETS)
        self.assertIsNone(release.scoped_sets())
        r = SimpleNamespace()
        self.assertEqual(release.Release.split_packages(r), list(release.SPLIT_PACKAGES))

    def test_partial_vendor_and_no_host_owner_refused(self):
        for bad in ("sm_89", "sm_80", "gfx942", "sm_89,gfx942", "sm_90a", "sm_89,sm_89,sm_80"):
            with self.assertRaises(SystemExit, msg=bad):
                release_reuse.scope_linux_sets(bad)
            self.assertEqual(release_reuse.LINUX_SETS, release_reuse.ALL_LINUX_SETS)

    def test_gfx950_is_opt_in_beside_gfx942(self):
        # lane amd-gfx950-1 (2026-11-28): the MI350 set is built only by name, after the required sets, and never
        # without gfx942 (the amd wheel's one slot); the default and every release stay the three required sets
        self.assertNotIn(("hip", "gfx950"), release_reuse.ALL_LINUX_SETS)
        self.assertEqual(release_reuse.scope_linux_sets("gfx950,sm_89,sm_80,gfx942"),
                         (("cuda", "sm_89"), ("cuda", "sm_80"), ("hip", "gfx942"), ("hip", "gfx950")))
        self.assertEqual(release_reuse.scoped_wheels(), ["nvidia", "amd"])
        legs = release.github_legs(SimpleNamespace(rel=Path("/w/c"), commit=SHA, args=SimpleNamespace()))
        self.assertEqual([l.name for l in legs], ["cuda-sm_89", "cuda-sm_80", "hip-gfx942", "hip-gfx950"])
        gfx950 = legs[-1].command
        self.assertEqual(gfx950[gfx950.index("--arch") + 1], "gfx950")
        self.assertEqual(release.scoped_sets(), ["cuda/sm_89", "cuda/sm_80", "hip/gfx942", "hip/gfx950"])
        names = {(b.vendor, b.arch) for b in release_reuse.bindings(release_reuse.LINUX) if b.tier != "host"}
        self.assertEqual(names, {("cuda", "sm_89"), ("cuda", "sm_80"), ("hip", "gfx942"), ("hip", "gfx950")})
        self.assertEqual(release_reuse.timed_sets("gfx950"), {("hip", "gfx950")})
        release_reuse.scope_linux_sets("")
        for bad in ("sm_89,sm_80,gfx950", "gfx950", "sm_89,sm_80,gfx942,gfx950,gfx950"):
            with self.assertRaises(SystemExit, msg=bad):
                release_reuse.scope_linux_sets(bad)
            self.assertEqual(release_reuse.LINUX_SETS, release_reuse.ALL_LINUX_SETS)

    def test_release_refuses_scoped_sets(self):
        release_reuse.scope_linux_sets("sm_89,sm_80")
        args = release.release_parser().parse_args(["0.8.67", "--state-dir", "/nonexistent-x"])
        with self.assertRaises(SystemExit) as cm:
            release.Release(args)
        self.assertIn("a release builds every set", str(cm.exception))
        with self.assertRaises(SystemExit):
            release.release_parser().parse_args(["0.8.67", "--targets", "sm_89,sm_80"])


class OursOnlyVenv(unittest.TestCase):
    def test_pins_come_from_the_lock(self):
        import bench_board
        reqs = bench_board.ours_only_requirements(bench_board.opponent_pins())
        self.assertTrue(reqs[0].startswith("scikit-learn=="), reqs)
        for name in bench_board.OURS_ONLY_LOCKED:
            pin = [r for r in reqs if r.startswith(name + "==")]
            self.assertEqual(len(pin), 1, reqs)
            self.assertEqual(pin[0], "%s==%s" % (name, bench_board.locked_version(name)))


class OverPyPILimit(unittest.TestCase):
    """candidate.json `over_pypi_limit`: the measurement build's wheels over their PyPI file limit, read from the
    split-audit.json linux-pack writes beside them (Andrew 2026-11-28: a measurement build may cross 100 MiB)."""

    def test_records_the_over_limit_rows_of_the_split_audit(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            final = Path(tmp)
            self.assertEqual(RC.over_limit_record(final), [])          # no split-audit.json
            (final / "split-audit.json").write_text(json.dumps(dict(problems=[], wheels=[])))
            self.assertEqual(RC.over_limit_record(final), [])          # a release's audit: no over_limit key
            row = dict(wheel="mojolearn_core-0.9.0.dev0+0123456789ab-py3-none-x.whl", distribution="mojolearn-core",
                       compressed_bytes=120 * 2**20, pypi_limit_bytes=100 * 2**20)
            (final / "split-audit.json").write_text(json.dumps(dict(problems=[], wheels=[], over_limit=[row])))
            self.assertEqual(RC.over_limit_record(final), [row])
            (final / "split-audit.json").write_text("not json")
            self.assertEqual(RC.over_limit_record(final), [])


if __name__ == "__main__":
    unittest.main()
