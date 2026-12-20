# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn
"""bincache.scope_build_defines: a candidate B set's MOJOLEARN_BUILD_DEFINES reaches only the builds whose closure
names the define (the old graph's tools/release.py candidate --defines)."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bincache  # noqa: E402


class ScopeDefines(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        (self.repo / "bindings").mkdir()
        (self.repo / "em").mkdir()
        (self.repo / "em" / "loop.mojo").write_text('comptime E = env_get_int["MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS", 4]()\n')
        (self.repo / "em" / "other.mojo").write_text("fn f(): pass  # MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKSX\n")
        (self.repo / "bindings" / "build_defines.sh").write_text("# MOJOLEARN_IDN_GEMM_SPLIT_MIN_LEAVES spelled here\n")
        (self.repo / "bindings" / "build_em.sh").write_text("#!/bin/sh\n")

    def tearDown(self):
        self.tmp.cleanup()

    def scope(self, closure, defines):
        sc = dict(closure={c: "0" * 64 for c in closure},
                  inputs=dict(files=["bindings/build_defines.sh", "bindings/build_em.sh"]))
        env = {"MOJOLEARN_BUILD_DEFINES": defines, "PATH": "/bin"}
        with mock.patch.object(bincache, "source_closure", return_value=sc):
            return bincache.scope_build_defines(self.repo, self.repo / "bindings" / "build_em.sh", [], env)

    def test_reader_keeps_only_its_define(self):
        env, kept = self.scope(["em/loop.mojo"], "MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS=192,MOJOLEARN_IDN_GEMM_SPLIT_MIN_LEAVES=8")
        self.assertEqual(kept, ["MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS=192"])
        self.assertEqual(env["MOJOLEARN_BUILD_DEFINES"], "MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS=192")

    def test_non_reader_builds_without_the_variable(self):
        # a longer identifier and build_defines.sh's own text are not reads
        env, kept = self.scope(["em/other.mojo"], "MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS=192,MOJOLEARN_IDN_GEMM_SPLIT_MIN_LEAVES=8")
        self.assertEqual(kept, [])
        self.assertNotIn("MOJOLEARN_BUILD_DEFINES", env)
        self.assertEqual(env["PATH"], "/bin")

    def test_comment_and_tombstone_mentions_are_not_reads(self):
        # a comment-only unit keeps the define-free key
        (self.repo / "em" / "guard.mojo").write_text(
            "    # MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS: refusal removed (restored; owed B arm)\n"
            "# TOMBSTONE: MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS deleted; `-D MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS`\n"
            '#: "MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS" quoted in a comment\n')
        env, kept = self.scope(["em/guard.mojo"], "MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS=192")
        self.assertEqual(kept, [])
        self.assertNotIn("MOJOLEARN_BUILD_DEFINES", env)

    def test_name_on_its_own_line_after_is_defined_is_a_read(self):
        (self.repo / "em" / "split.mojo").write_text(
            'comptime X = not is_defined[\n    # kept\n    "MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS"\n]()\n')
        _, kept = self.scope(["em/split.mojo"], "MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS")
        self.assertEqual(kept, ["MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS"])

    def test_a_script_names_it_by_the_whole_word(self):
        (self.repo / "bindings" / "build_em.sh").write_text("#!/bin/sh\n# MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS\n")
        _, kept = self.scope([], "MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS")
        self.assertEqual(kept, ["MOJOLEARN_IDN_GEMM_TILE_MIN_BLOCKS"])

    def test_unreadable_closure_keeps_every_define(self):
        env = {"MOJOLEARN_BUILD_DEFINES": "A=1,B"}
        with mock.patch.object(bincache, "source_closure", side_effect=bincache.UnkeyableBuild("x")):
            out, kept = bincache.scope_build_defines(self.repo, "bindings/build_em.sh", [], env)
        self.assertEqual(out, env)
        self.assertEqual(kept, ["A=1", "B"])

    def test_unset_is_untouched(self):
        env = {"PATH": "/bin"}
        self.assertEqual(bincache.scope_build_defines(self.repo, "x", [], env), (env, None))


# (HostUnitReadsADefine keyed the real merged CPU host group _mojolearn_native_x_host through bindings/merged_build.sh;
# it went with the merged groups, lane old-python-core r4 B 2026-12-08, recoverable at 216b2387dc.)


class KeyReaders(unittest.TestCase):
    """bincache.reads_define (the key's rule) names exactly the files that read a define: a read in code, a name on
    its own line inside is_defined[...] and a script's whole word; never a comment, a tombstone or a longer name.
    (The second copy of this rule, the old reuse planner's release_reuse.define_readers, went with the old release
    graph, lane leftovers-tools 2026-12-09; the rule lives once, here.)"""

    def test_the_readers_of_a_define(self):
        name = "MOJOLEARN_ZZ_AGREE"
        files = {"a.mojo": 'comptime A = is_defined["%s"]()\n' % name,
                 "b.mojo": "# %s: refusal removed\n# TOMBSTONE: %s\n" % (name, name),
                 "c.mojo": 'comptime C = is_defined[\n    "%s"\n]()\n' % name,
                 "d.mojo": "fn f(): pass  # %sX\n" % name,
                 "e.sh": "echo %s\n" % name}
        key = {rel for rel, text in files.items() if bincache.reads_define(rel, text, name)}
        self.assertEqual(key, {"a.mojo", "c.mojo", "e.sh"})


# (LinuxCpuFeaturesArePinned read the --target-cpu pins of the real bindings/*.sh build scripts, deleted with the old
# package, lane old-python-core r4 B 2026-12-08.)


if __name__ == "__main__":
    unittest.main()
