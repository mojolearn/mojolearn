"""The GitHub build route (--build-backend github, 2026-09-27): the workflow is
manual only and runs the CPU build box's image and overlay, the planner splits
each set exactly once, a job's URL map keeps only its own upload slots, a shard
builds only its own bindings, and `run` (with a stub gh) dispatches, waits,
downloads into the cpu-box leg layout and admits only a tree its proof names.
Stdlib only; no network, no GitHub, no Mojo.

    python3 -m pytest -q tools/test_release_github_build.py
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import release_github_build as rgb  # noqa: E402
import bincache  # noqa: E402

sys.argv = [sys.argv[0]]
# ONE release module per process: a second copy made here rebinds the shared StepFailed to its own class
# (release.py did so at import for the old release_identity_wheels, deleted; at 838ad63a2e), so every other file's pytest.raises(release.StepFailed)
# stopped catching the refusals once this file was collected (the full-suite run).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import release as rel  # noqa: E402
C = "c" * 40
WF = ROOT / ".github/workflows/release-linux-build.yml"


def ptx_shipped():
    """Whether a release ships the NVIDIA PTX slot: gpu_plugins `ptx_shipped`
    (off since 0.8.39 while PyPI's 100 MiB mojolearn-nvidia limit stands)."""
    from verify_linux_surface_qualification import load_gpu_plugins
    return load_gpu_plugins().PLUGINS["cuda"].get("ptx_shipped", True)


#: The release's Linux legs in release_reuse.LINUX_SETS order, read from the registry.
RELEASE_LEGS = ["cuda-sm_89"] + (["cuda-sm_80"] if ptx_shipped() else []) + ["hip-gfx942"]


class Workflow(unittest.TestCase):
    def test_manual_only_and_never_interpolates_the_map_url(self):
        text = WF.read_text()
        # shard, assemble and the host producer each carry a .libs/ runtime closure
        self.assertEqual(text.count("include-hidden-files: true"), 3)
        on = text.split("\non:\n", 1)[1].split("\npermissions:", 1)[0]
        self.assertIn("workflow_dispatch:", on)
        for trigger in ("push:", "pull_request", "schedule:"):
            self.assertNotIn(trigger, on)
        self.assertNotIn("inputs.map_url", text)
        self.assertNotIn("inputs.host_donor_url", text)
        self.assertIn('--event "$GITHUB_EVENT_PATH"', text)

    def test_merged_jobs_get_swap_modes_and_the_cache_only_without_r2(self):
        text = WF.read_text()
        self.assertEqual(text.count("gha_release_box.sh swap"), 3)   # shard, assemble and host
        self.assertIn("SWAP_GIB: ${{ matrix.swap_gib }}", text)
        self.assertEqual(text.count('GHA_RELEASE_MODES="$MODES"'), 2)
        self.assertEqual(text.count("steps.map.outputs.r2 == 'false'"), 3)  # restore, prune, save
        self.assertIn("timeout-minutes: 360", text)
        gha = (ROOT / "tools/gha_release_box.sh").read_text()
        self.assertIn('export MOJOLEARN_RELEASE_MODES="${GHA_RELEASE_MODES:-identical}"', gha)
        self.assertIn('export RELEASE_MERGED_TIMEOUT_SECONDS="$GHA_MERGED_TIMEOUT_SECONDS"', gha)
        sys.path.insert(0, str(ROOT / "tools"))
        import release_limits
        self.assertLessEqual(release_limits.LIMITS["GHA_MERGED_TIMEOUT_SECONDS"],
                             release_limits.LIMITS["CPU_BOX_RELEASE_BUILD_SECONDS"])
        # the release modes are never a cache-key field, so passing them keeps every key the cpu box's
        self.assertNotIn("MOJOLEARN_RELEASE_MODES", bincache.build_env({"MOJOLEARN_RELEASE_MODES": "identical"}))

    def test_the_host_job_runs_the_sources_own_producer_from_a_git_checkout(self):
        text = WF.read_text()
        host = text.split("\n  host:\n", 1)[1]
        self.assertIn('-v "$GITHUB_WORKSPACE/src:/root/mojolearn"', host)
        self.assertIn("gha_release_box.sh host host", host)
        self.assertIn("release_github_build.py donor --event", host)
        gha = (ROOT / "tools/gha_release_box.sh").read_text()
        self.assertIn('tools/release_host_build.py build --root "$R"', gha)
        self.assertIn("--pixi-env default", gha)
        self.assertIn("'patchelf==0.17.2.4'", gha)

    def test_same_image_and_overlay_as_the_cpu_box(self):
        box = (ROOT / "tools/release_linux_build.sh").read_text()
        image = re.search(r"^IMAGE='([^']+)'", box, re.M).group(1)
        self.assertEqual(rgb.IMAGE, image)
        self.assertIn("IMAGE: " + image, WF.read_text())
        overlay = re.search(r'^OVERLAY="([^"]+)"', box, re.M).group(1).split()
        self.assertEqual(list(rgb.OVERLAY), overlay)
        gha_box = (ROOT / "tools/gha_release_box.sh").read_text()
        self.assertIn('OVERLAY="' + " ".join(overlay) + '"', gha_box)
        cpu_leg = (ROOT / "tools/runpod_cpu_leg.sh").read_text()
        self.assertIn("PIXI_VERSION=" + re.search(r"^PIXIVER=(\S+)", gha_box, re.M).group(1), cpu_leg)
        for ex in rgb.SOURCE_EXCLUDES:
            self.assertIn("'" + ex + "'", cpu_leg)
            self.assertIn(ex, WF.read_text())

    def test_partition_is_the_cpu_box_partition(self):
        # bincache_leg.sh's slug of "runpod-cpu:<image>", as 0.8.24's hip leg staged it
        self.assertEqual(rgb.partition(), "none/runpod-cpu-rocm-dev-ubuntu-22.04-sha256-"
                         "a3850e6638c6c390436ef1aacd72fd1359af36083ac823d5136818206998")


BUILD_SETS = r'''#!/usr/bin/env bash
TIERS="${MOJOLEARN_BUILD_TIERS:-fast identical}"
SCRIPTS="${MOJOLEARN_BUILD_SCRIPTS:-build_gbdt.sh build_rf.sh}"
EXT_NAMES="_mojolearn_gbdt _mojolearn_rf"
FAST_CLASSICAL_SCRIPTS="build.sh"
IDENTICAL_ONLY_SCRIPTS="build_mamba.sh"
PACKAGE_BYTE_LM=${MOJOLEARN_PACKAGE_BYTE_LM:-0}
tier_scripts() {
  printf '%s' "$SCRIPTS"
  if [[ "$1" = identical ]]; then printf ' %s' "$IDENTICAL_ONLY_SCRIPTS"; fi
  if [[ "$1" = identical || "$1" = fast ]]; then printf ' %s' "$FAST_CLASSICAL_SCRIPTS"; fi
  if [[ "$PACKAGE_BYTE_LM" = 1 && "$1" = identical ]]; then printf ' build_byte_lm.sh'; fi
  if [[ "$PACKAGE_BYTE_LM" = 1 && "$1" = identical ]]; then
    for f in $HOST_FAMILIES; do printf ' build_%s_host.sh' "$f"; done
  fi
  printf '\n'
}
HOST_FAMILIES="core svm"
host_so() { printf 'x'; }
echo SHOULD NOT RUN
'''


class Plan(unittest.TestCase):
    def test_the_sources_own_lists_split_once_each(self):
        src = Path(tempfile.mkdtemp())
        (src / "bindings/linux").mkdir(parents=True)
        (src / "bindings/linux/build_sets.sh").write_text(BUILD_SETS)
        builds = rgb.set_builds(src)
        names = sorted(e for e, _ in builds)
        self.assertEqual(names, sorted([
            "fast:build_gbdt.sh", "fast:build_rf.sh", "fast:build.sh",
            "identical:build_gbdt.sh", "identical:build_rf.sh", "identical:build_mamba.sh", "identical:build.sh",
            "identical:build_byte_lm.sh", "identical:build_core_host.sh", "identical:build_svm_host.sh"]))
        self.assertEqual({e for e, h in builds if h}, {"identical:build_core_host.sh", "identical:build_svm_host.sh"})
        shards = rgb.split(builds, 4)
        seen = [e for s in shards for e in s["only"].split()]
        self.assertEqual(sorted(seen), names)
        self.assertEqual(shards, rgb.split(list(reversed(builds)), 4))
        # the heaviest build goes first, onto shard 0
        heaviest = min(builds, key=lambda b: (-rgb.WEIGHTS.get(b[0], rgb.DEFAULT_HOST_WEIGHT if b[1] else rgb.DEFAULT_GPU_WEIGHT), b[0]))[0]
        self.assertIn(heaviest, shards[0]["only"].split())


#: The same lists with build_sets.sh's merged switch and THIS checkout's pool
#: (MOJOLEARN_MERGED_BINDINGS, lane/merged-bindings; one job per merged group since 0.8.59).
REAL_POOL_JOBS = re.search(r"^pool_jobs\(\) \{.*?^\}\n", (ROOT / "bindings/linux/build_sets.sh").read_text(),
                           re.M | re.S).group(0)
MERGED_BUILD_SETS = BUILD_SETS.replace("host_so() { printf 'x'; }", "host_so() { printf 'x'; }\nrunning=0\n"
                                       + REAL_POOL_JOBS + "echo SHOULD NOT RUN EITHER\n").replace(
    'PACKAGE_BYTE_LM=${MOJOLEARN_PACKAGE_BYTE_LM:-0}',
    'PACKAGE_BYTE_LM=${MOJOLEARN_PACKAGE_BYTE_LM:-0}\nMERGED=$(python3 bindings/linux/merged_layout.py enabled) || exit 2'
    '\nADAPTERS=0')
#: The fixture's merged groups: two device groups per tier (the byte LM joins
#: the identical sequence group) and two host groups.
FIXTURE_GROUPS = {
    "_doc": ["fixture"], "index_file": "_mojolearn_merged.json",
    "dirs": {
        "fast": {"path": "", "groups": {"_mojolearn_native": ["_mojolearn", "_mojolearn_rf"],
                                        "_mojolearn_native_trees": ["_mojolearn_gbdt"]}, "optional": {}},
        "identical": {"path": "identical",
                      "groups": {"_mojolearn_native": ["_mojolearn", "_mojolearn_rf"],
                                 "_mojolearn_native_trees": ["_mojolearn_gbdt"],
                                 "_mojolearn_native_sequence": ["_mojolearn_mamba"]},
                      "optional": {"_mojolearn_byte_lm": {"group": "_mojolearn_native_sequence",
                                                          "platforms": ["darwin", "linux"]}}},
        "host": {"path": "host", "groups": {"_mojolearn_native_host": ["_mojolearn_core_host"],
                                            "_mojolearn_native_forest_host": ["_mojolearn_svm_host"]},
                 "optional": {}}},
    "darwin_metal1": [], "darwin_metal1_suffix": "_m1"}
FAST = ["fast:merged_build.sh:_mojolearn_native", "fast:merged_build.sh:_mojolearn_native_trees"]
IDENTICAL = ["identical:merged_build.sh:_mojolearn_native", "identical:merged_build.sh:_mojolearn_native_sequence",
             "identical:merged_build.sh:_mojolearn_native_trees"]
HOST = ["host:merged_build.sh:_mojolearn_native_forest_host", "host:merged_build.sh:_mojolearn_native_host"]


def merged_source(default="1"):
    src = Path(tempfile.mkdtemp())
    (src / "bindings/linux").mkdir(parents=True)
    (src / "tools").mkdir()
    (src / "bindings").mkdir()
    (src / "bindings/linux/build_sets.sh").write_text(MERGED_BUILD_SETS)
    layout = (ROOT / "bindings/linux/merged_layout.py").read_text()
    if default != "1":
        layout = layout.replace('get(SWITCH, "1")', 'get(SWITCH, "%s")' % default)
    (src / "bindings/linux/merged_layout.py").write_text(layout)
    (src / "tools/merged_bindings.py").write_text((ROOT / "tools/merged_bindings.py").read_text())
    (src / "bindings/merged_groups.json").write_text(json.dumps(FIXTURE_GROUPS))
    return src


class MergedPlan(unittest.TestCase):
    def test_device_compile_only_never_schedules_host_or_assembly(self):
        with unittest.mock.patch.object(rgb, "check_counts", lambda *a, **k: None):
            doc = rgb.build_plan(merged_source(), ["sm_80"], 6, modes=["identical"], compile_groups="device")
        self.assertTrue(doc["compile_only"])
        self.assertEqual({r["only"] for r in doc["matrix"]["include"]}, set(IDENTICAL))
        self.assertEqual(doc["estimate"]["total"]["jobs"], 1 + len(IDENTICAL))
        self.assertFalse(doc["host"])
        self.assertIn("inputs.compile_groups == ''", WF.read_text().split("  assemble:", 1)[1])

    def test_explicit_group_selection_is_exact_and_unknown_groups_refuse(self):
        with unittest.mock.patch.object(rgb, "check_counts", lambda *a, **k: None):
            doc = rgb.build_plan(merged_source(), ["sm_89"], 6, compile_groups=HOST[0])
            self.assertEqual([r["only"] for r in doc["matrix"]["include"]], [HOST[0]])
            with self.assertRaisesRegex(SystemExit, "unknown"):
                rgb.build_plan(merged_source(), ["sm_80"], 6, compile_groups="host:typo")
            with self.assertRaisesRegex(SystemExit, "no host producer"):
                rgb.build_plan(merged_source(), ["sm_80", "host"], 6, compile_groups="device")

    def test_the_merged_pool_is_planned_exactly(self):
        ps = rgb.plan_set(merged_source())
        self.assertTrue(ps["merged"])
        # one pool job per merged group of the source's own manifest
        self.assertEqual(sorted(e for e, _ in ps["builds"]), sorted(FAST + HOST + IDENTICAL))
        self.assertEqual({e for e, h in ps["builds"] if h}, set(HOST))
        # members are the bindings each merged file holds (the byte LM joins its named group)
        self.assertEqual(ps["members"], {FAST[0]: 2, FAST[1]: 1, IDENTICAL[0]: 2, IDENTICAL[1]: 2, IDENTICAL[2]: 1,
                                         HOST[0]: 1, HOST[1]: 1})
        self.assertEqual(ps["shares"][IDENTICAL[0]], 2 / 5)
        w = lambda e: rgb.WEIGHTS.get(e, rgb.DEFAULT_GPU_WEIGHT)
        self.assertEqual(ps["weights"]["fast:merged_build.sh:_mojolearn_native"], w("fast:build_rf.sh") + w("fast:build.sh"))
        self.assertEqual(ps["weights"][IDENTICAL[1]], w("identical:build_mamba.sh") + w("identical:build_byte_lm.sh"))
        self.assertEqual(ps["weights"]["host:merged_build.sh:_mojolearn_native_host"],
                         rgb.WEIGHTS["identical:build_core_host.sh"])
        self.assertEqual(len(ps["per_binding"]), 10)
        # the planner ignores the caller's switch: the box gets none
        old = os.environ.get("MOJOLEARN_MERGED_BINDINGS")
        os.environ["MOJOLEARN_MERGED_BINDINGS"] = "0"
        try:
            self.assertTrue(rgb.plan_set(merged_source())["merged"])
        finally:
            os.environ.pop("MOJOLEARN_MERGED_BINDINGS") if old is None else os.environ.__setitem__(
                "MOJOLEARN_MERGED_BINDINGS", old)

    def test_a_per_binding_source_plans_its_scripts_through_pool_jobs(self):
        ps = rgb.plan_set(merged_source(default="0"))
        self.assertFalse(ps["merged"])
        self.assertEqual(sorted(e for e, _ in ps["builds"]), sorted(e for e, _ in ps["per_binding"]))
        self.assertEqual(len(ps["builds"]), 10)

    def run_plan(self, src, *extra):
        d = Path(tempfile.mkdtemp())
        with unittest.mock.patch.object(rgb, "check_counts", lambda src, builds, modes=None: None):
            rc = rgb.main(["plan", "--src", str(src), "--sets", "sm_89 gfx942", "--shards", "6",
                           "--json", str(d / "plan.json"), *extra])
        return rc, json.loads((d / "plan.json").read_text())

    def test_one_merged_compile_per_shard_with_swap_for_its_peak(self):
        rc, doc = self.run_plan(merged_source())
        self.assertEqual(rc, 0)
        self.assertEqual((doc["layout"], doc["shards"], doc["builds"]), ("merged", 7, 7))
        self.assertEqual(doc["jobs_per_set"], rgb.MERGED_JOBS_PER_SET)
        self.assertGreaterEqual(doc["jobs_per_set"], doc["shards"] + 1)
        rows = doc["matrix"]["include"]
        # sm_89: the two host groups (recorded 6.0 + 6.5 GiB) share one runner (pack_units); gfx942 has no
        # recorded peaks, so every unit keeps its own job
        self.assertEqual(len(rows), 13)
        packed = [r for r in rows if r["n"] > 1]
        self.assertEqual([(r["arch"], r["only"].split()) for r in packed], [("sm_89", sorted(HOST))])
        self.assertEqual(packed[0]["peak_gib"], sum(rgb.UNIT_PEAK_GIB[("host", e.split(":")[2], "cuda")] for e in HOST))
        self.assertEqual(packed[0]["swap_gib"], rgb.swap_gib(packed[0]["peak_gib"]))
        for arch, vendor in (("sm_89", "cuda"), ("gfx942", "hip")):
            mine = [r for r in rows if r["arch"] == arch and r["n"] == 1]
            self.assertEqual(sorted(e for r in rows if r["arch"] == arch for e in r["only"].split()),
                             sorted(FAST + HOST + IDENTICAL))
            self.assertEqual(len({r["shard"] for r in rows if r["arch"] == arch}),
                             len([r for r in rows if r["arch"] == arch]))
            for r in mine:
                tier, _script, group = r["only"].split(":")
                self.assertEqual(r["peak_gib"], rgb.UNIT_PEAK_GIB[(tier, group, vendor)])
                self.assertEqual(r["swap_gib"], rgb.swap_gib(r["peak_gib"]))
                self.assertEqual(r["unit"], tier + "-merged_build-" + group)
                # every group fits a free runner without heavy swap
                self.assertLessEqual(r["swap_gib"], 2)
        # the assemble job compiles one unit at a time: its swap is the largest single unit's, packed units included
        self.assertEqual(doc["assemble_swap_gib"],
                         max(rgb.swap_gib(rgb.unit_peak_gib(e, r["vendor"], True)) for r in rows
                             for e in r["only"].split()))
        # the heaviest group goes onto shard 0
        self.assertTrue(rows[0]["only"].startswith("identical:merged_build.sh:"))

    def test_units_at_once_fill_the_runner_at_one_compiler_thread(self):
        # ONE compiler thread per unit (Andrew 2026-12-06): a runner's units at once are its vCPUs, and the
        # workflow's `jobs` input defaults to auto (tools/gha_release_box.sh: the runner's cores).
        self.assertEqual(rgb.UNITS_PER_JOB, rgb.RUNNER_VCPU)
        self.assertEqual(rgb.units_at_once("auto"), "auto")
        self.assertEqual(rgb.units_at_once("4"), "4")
        for bad in ("0", "17", "two", "04", ""):
            with self.assertRaises(argparse.ArgumentTypeError):
                rgb.units_at_once(bad)
        wf = (Path(rgb.__file__).resolve().parents[1] / ".github/workflows/release-linux-build.yml").read_text()
        self.assertIn('default: "auto"', wf.split("jobs:", 1)[1].split("modes:", 1)[0])
        box = (Path(rgb.__file__).resolve().parent / "gha_release_box.sh").read_text()
        self.assertIn('JOBS=${GHA_BUILD_JOBS:-auto}', box)
        # auto: the runner's cores (at most 16) in a shard, whose units the planner packed to fit its RAM; one
        # unit in every other mode (an assemble job's cache miss compiles under swap sized for one unit).
        auto = box.split('if [[ "$JOBS" = auto ]]; then', 1)[1].split("\nfi\n", 1)[0]
        self.assertIn('if [[ "$MODE" = shard ]]; then', auto)
        self.assertIn("JOBS=$(nproc); (( JOBS <= 16 )) || JOBS=16", auto)
        self.assertIn("else\n        JOBS=1\n", auto)

    def test_pack_units_fits_the_recorded_peaks_and_keeps_indices(self):
        def r(i, group, tier="host"):
            entry = f"{tier}:merged_build.sh:{group}"
            return dict(arch="sm_89", vendor="cuda", set_index=0, shard=i, only=entry, n=1, weight=1,
                        peak_gib=rgb.unit_peak_gib(entry, "cuda", True), swap_gib=0, unit=rgb.unit_slug(entry))
        rows = [r(0, "_mojolearn_native", "identical"), r(1, "_mojolearn_native_series_host"),
                r(2, "_mojolearn_native_x_host"), r(3, "_mojolearn_native_catalog_host"),
                r(4, "_mojolearn_native_unrecorded_host")]
        out = rgb.pack_units(rows)
        groups = [sorted(x["only"].split()) for x in out]
        # 12.5 GiB fits nothing beside it; x_host 9.0 takes the largest that fits (catalog 6.0: 15.0); series 5.5
        # is left alone; a unit with no record keeps its own job
        self.assertIn(["identical:merged_build.sh:_mojolearn_native"], groups)
        self.assertIn(sorted(["host:merged_build.sh:_mojolearn_native_x_host",
                              "host:merged_build.sh:_mojolearn_native_catalog_host"]), groups)
        self.assertIn(["host:merged_build.sh:_mojolearn_native_series_host"], groups)
        self.assertIn(["host:merged_build.sh:_mojolearn_native_unrecorded_host"], groups)
        self.assertEqual(sorted(x["shard"] for x in out), [0, 1, 2, 4])
        self.assertEqual(rgb.pack_units(rows, per_job=1), rows)

    def test_the_release_modes_choose_the_tiers(self):
        rc, doc = self.run_plan(merged_source(), "--modes", "identical")
        self.assertEqual(rc, 0)
        self.assertEqual(doc["modes"], ["identical"])
        # a packed row names its units space-separated (pack_units)
        self.assertEqual(sorted(e for r in doc["matrix"]["include"] if r["arch"] == "sm_89" for e in r["only"].split()),
                         sorted(HOST + IDENTICAL))

    def test_a_compile_no_free_runner_can_hold_is_refused_with_one_sentence(self):
        big = {**rgb.UNIT_PEAK_GIB, ("identical", "_mojolearn_native_trees", "cuda"): 100}
        with unittest.mock.patch.object(rgb, "UNIT_PEAK_GIB", big), \
                unittest.mock.patch.object(rgb, "check_counts", lambda src, builds, modes=None: None):
            with self.assertRaises(SystemExit) as cm:
                rgb.main(["plan", "--src", str(merged_source()), "--sets", "sm_89", "--shards", "6"])
        msg = str(cm.exception)
        self.assertIn("identical:merged_build.sh:_mojolearn_native_trees", msg)
        self.assertIn("tools/release_linux_build.sh", msg)
        self.assertEqual(msg.count(". "), 0, "one sentence")

    def test_the_planning_peaks_cover_every_recorded_peak(self):
        # whole-set compiles before the 0.8.59 split: 0.8.57 cpu box (guard): sm_89 48.59, sm_80 48.12,
        # gfx942 47.87 GiB; DO MI325X 2026-10-20: fast 36.6 GB; the host compile was killed at 16.0 GB on
        # a free runner (run 40272710760)
        for key, peak in ((("identical", "cuda"), 48.59), (("identical", "hip"), 47.87),
                          (("fast", "cuda"), 36.6), (("fast", "hip"), 36.6), (("host", "cuda"), 16.0),
                          (("host", "hip"), 16.0)):
            self.assertGreaterEqual(rgb.WHOLE_DIR_PEAK_GIB[key], peak)
            self.assertLessEqual(rgb.swap_gib(rgb.WHOLE_DIR_PEAK_GIB[key]), rgb.SWAP_MAX_GIB)
            # an unlisted group (a stem a split added) plans at the largest measured row of its tier and
            # vendor; a tier with no measured row at its directory's whole-set peak
            measured = [v for (t, _g, vv), v in rgb.UNIT_PEAK_GIB.items() if (t, vv) == key]
            self.assertEqual(rgb.unit_peak_gib(key[0] + ":merged_build.sh:_mojolearn_unlisted", key[1], True),
                             max(measured) if measured else rgb.WHOLE_DIR_PEAK_GIB[key])
        self.assertEqual(rgb.unit_peak_gib("adapters:merged_build.sh:_mojolearn_unlisted", "cuda", True),
                         max(rgb.WHOLE_DIR_PEAK_GIB.values()))

    def test_every_real_group_has_a_planning_peak_that_fits_a_runner(self):
        # the per-group rows name exactly this checkout's groups, and none needs more than light swap
        sys.path.insert(0, str(ROOT / "tools"))
        import merged_bindings as mb
        for tier in ("identical", "fast", "host"):
            stems = {stem for stem, _cls, _m in mb.plan(tier, "linux", True)}
            # every row names a group of this checkout (no stale rows); a group a split added has no row
            # until its first build and plans at its tier's largest measured row (unit_peak_gib)
            self.assertLessEqual({g for t, g, _v in rgb.UNIT_PEAK_GIB if t == tier}, stems)
            for vendor in ("cuda", "hip"):
                for stem in stems:
                    peak = rgb.unit_peak_gib(tier + ":merged_build.sh:" + stem, vendor, True)
                    self.assertLessEqual(rgb.swap_gib(peak), 2)
        # The 216d04c7c host run peaked at 13.24 GiB. Its rounded planning
        # peak plus headroom now reserves the same two GiB of light swap.
        self.assertGreaterEqual(rgb.UNIT_PEAK_GIB[("host", "_mojolearn_native_host", "cuda")], 13.24)
        self.assertGreaterEqual(rgb.UNIT_PEAK_GIB[("host", "_mojolearn_native_tokenizer_host", "cuda")], 9.28)
        self.assertGreaterEqual(rgb.UNIT_PEAK_GIB[("host", "_mojolearn_native_host", "hip")], 12.88)
        self.assertGreaterEqual(rgb.UNIT_PEAK_GIB[("host", "_mojolearn_native_tokenizer_host", "hip")], 9.25)
        self.assertGreaterEqual(rgb.UNIT_PEAK_GIB[("host", "_mojolearn_native_x_host", "hip")], 10.37)
        self.assertLessEqual(rgb.swap_gib(rgb.HOST_PRODUCER_PEAK_GIB), 2)

    def test_the_host_producer_needs_a_donor(self):
        with self.assertRaisesRegex(SystemExit, "donor"):
            rgb.build_plan(merged_source(), ["host"], 6)
        doc = rgb.build_plan(merged_source(), ["host"], 6, host_donor=True)
        self.assertEqual((doc["sets"], doc["host"], doc["matrix"]["include"]), ([], True, []))
        self.assertEqual(doc["host_swap_gib"], rgb.swap_gib(rgb.HOST_PRODUCER_PEAK_GIB))
        # Observed host peak plus headroom needs at most a small swap allowance.
        self.assertLessEqual(doc["host_swap_gib"], 2)
        with unittest.mock.patch.object(rgb, "check_counts", lambda src, builds, modes=None: None):
            doc = rgb.build_plan(merged_source(), ["sm_89", "host"], 6)
        self.assertEqual((doc["sets"], doc["host"]), (["sm_89"], True))
        self.assertIn("host", doc["estimate"]["per_set"])

    def test_the_real_source_plans_per_its_layout(self):
        merged = rgb.source_merged(ROOT)
        if not merged:
            self.skipTest("this checkout builds per-binding")
        ps = rgb.plan_set(ROOT, ("identical",))
        sys.path.insert(0, str(ROOT / "tools"))
        import merged_bindings as mb
        want = sorted("%s:merged_build.sh:%s" % (d, stem) for d in ("identical", "host")
                      for stem, _cls, _m in mb.plan(d, "linux", True))
        self.assertEqual(sorted(e for e, _ in ps["builds"]), want)
        rgb.check_counts(ROOT, ps["per_binding"], ("identical",))
        # every member of the real manifest is in exactly one group
        self.assertEqual(sum(ps["members"].values()), sum(1 for e, _ in ps["per_binding"]))
        doc = rgb.build_plan(ROOT, ["sm_89", "sm_80", "gfx942"], 6, ("identical",))
        rows = doc["matrix"]["include"]
        for arch in ("sm_89", "sm_80", "gfx942"):
            # every unit is in exactly one job; the NVIDIA sets pack units side by side (pack_units)
            self.assertEqual(sorted(e for r in rows if r["arch"] == arch for e in r["only"].split()), want)
        self.assertLess(len([r for r in rows if r["arch"] == "sm_89"]), len(want))
        self.assertEqual(len([r for r in rows if r["arch"] == "gfx942"]), len(want))
        self.assertEqual(doc["estimate"]["total"]["jobs"], 1 + len(rows) + 3)
        # the opt-in gfx950 set (lane amd-gfx950-1) plans exactly as gfx942: hip, every unit, one job each
        amd = rgb.build_plan(ROOT, ["gfx942", "gfx950"], 6, ("identical",))["matrix"]["include"]
        for arch in ("gfx942", "gfx950"):
            self.assertEqual({r["vendor"] for r in amd if r["arch"] == arch}, {"hip"})
            self.assertEqual(sorted(e for r in amd if r["arch"] == arch for e in r["only"].split()), want)

    def test_layout_reads_the_commit_without_a_checkout(self):
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        self.assertEqual(rgb.commit_merged(head), rgb.source_merged(ROOT))
        self.assertFalse(rgb.commit_merged("0" * 40))   # no such tree: per-binding
        self.assertFalse(rgb.commit_merged(head, {"MOJOLEARN_MERGED_BINDINGS": "0"}))


class RedBuildsReportEarly(unittest.TestCase):
    """lane fx-build-tools, 2026-11-18: the first failed shard cancels the others and no assemble follows it."""

    def test_shards_fail_fast_and_assemble_needs_their_success(self):
        text = (ROOT / ".github/workflows" / rgb.WORKFLOW).read_text()
        shard = text[text.index("\n  shard:\n"):text.index("\n  assemble:\n")]
        assemble = text[text.index("\n  assemble:\n"):text.index("\n  host:\n")]
        # fail-fast is on unless the repository variable MOJOLEARN_BUILD_KEEP_GOING is 1 (2026-11-29: a first
        # compile of a wave reports every broken group in one round); the default is still fail-fast.
        self.assertIn("fail-fast: ${{ vars.MOJOLEARN_BUILD_KEEP_GOING != '1' }}", shard)
        self.assertNotIn("fail-fast: false", shard)
        self.assertIn("(needs.shard.result == 'success' || needs.shard.result == 'skipped')", assemble)


class JobMap(unittest.TestCase):
    def test_only_this_jobs_slots_and_a_header_only_map_without_r2(self):
        d = Path(tempfile.mkdtemp())
        full = ["#partition\tp/q", "#image\ti", "#leg\tL", "get\t" + "a" * 64 + "\thttps://get"]
        full += ["put\t%03d\thttps://put/%03d" % (i, i) for i in range(3 * rgb.SLOTS_PER_JOB)]
        (d / "map.tsv").write_text("\n".join(full) + "\n")
        (d / "event.json").write_text(json.dumps({"inputs": {"map_url": (d / "map.tsv").as_uri()}}))
        rgb.main(["job-map", "--event", str(d / "event.json"), "--dest", str(d / "urls.tsv"),
                  "--set-index", "0", "--job", "1", "--jobs-per-set", "3"])
        m = bincache.read_map(d / "urls.tsv")
        self.assertEqual(len(m["get"]), 1)
        self.assertEqual([s for s, _ in m["put"]],
                         ["%03d" % i for i in range(rgb.SLOTS_PER_JOB, 2 * rgb.SLOTS_PER_JOB)])
        self.assertEqual(stat.S_IMODE(os.stat(d / "urls.tsv").st_mode), 0o600)
        (d / "event.json").write_text(json.dumps({"inputs": {"map_url": ""}}))
        rgb.main(["job-map", "--event", str(d / "event.json"), "--dest", str(d / "urls2.tsv"),
                  "--set-index", "0", "--job", "0", "--jobs-per-set", "3", "--leg", "99"])
        m = bincache.read_map(d / "urls2.tsv")
        self.assertEqual((m["get"], m["put"]), ({}, []))
        self.assertEqual(m["header"], {"partition": rgb.partition(), "image": rgb.IMAGE_DECL, "leg": "gha-99"})
        # the job learns whether R2 is its cache (else actions/cache)
        rgb.main(["job-map", "--event", str(d / "event.json"), "--dest", str(d / "urls3.tsv"),
                  "--set-index", "0", "--job", "0", "--jobs-per-set", "3", "--github-output", str(d / "out")])
        self.assertEqual((d / "out").read_text(), "r2=false\n")

    def test_the_donor_is_verified_by_its_sha256(self):
        import tarfile
        d = Path(tempfile.mkdtemp())
        (d / "src/build").mkdir(parents=True)
        (d / "src/build/build-provenance.json").write_text(json.dumps({"source_commit": C}))
        (d / "src/GHA/shards/0").mkdir(parents=True)
        (d / "src/GHA/shards/0/shard.tsv").write_text("original compile receipt\n")
        with tarfile.open(d / "donor.tar.gz", "w:gz") as tf:
            tf.add(str(d / "src/build"), arcname="build")
            tf.add(str(d / "src/GHA"), arcname="GHA")
        good = hashlib.sha256((d / "donor.tar.gz").read_bytes()).hexdigest()
        for sha, ok in (("0" * 64, False), (good, True)):
            (d / "event.json").write_text(json.dumps({"inputs": {"host_donor_url": (d / "donor.tar.gz").as_uri(),
                                                                 "host_donor_sha256": sha}}))
            dest = d / ("ok" if ok else "bad")
            if ok:
                self.assertEqual(rgb.main(["donor", "--event", str(d / "event.json"), "--dest", str(dest),
                                           "--github-output", str(d / "gho")]), 0)
                self.assertEqual((d / "gho").read_text(), "revision=%s\n" % C)
                self.assertTrue((dest / "build/build-provenance.json").is_file())
                self.assertEqual((dest / "GHA/shards/0/shard.tsv").read_text(), "original compile receipt\n")
            else:
                with self.assertRaisesRegex(SystemExit, "the dispatch named"):
                    rgb.main(["donor", "--event", str(d / "event.json"), "--dest", str(dest)])


class Shard(unittest.TestCase):
    def test_a_build_outside_the_shard_returns_without_running(self):
        d = Path(tempfile.mkdtemp())
        (d / "bindings").mkdir()
        marker = d / "ran"
        (d / "bindings/build_x.sh").write_text("echo ran > %s\n" % marker)
        env = dict(os.environ, MOJOLEARN_BINCACHE="0", MOJOLEARN_NUMERIC_MODE="fast",
                   MOJOLEARN_BINCACHE_SHARD_ONLY="identical:build_x.sh fast:build_y.sh")
        self.assertEqual(bincache.cmd_build([str(d / "bindings/build_x.sh")], env), 0)
        self.assertFalse(marker.exists())
        env["MOJOLEARN_NUMERIC_MODE"] = "identical"
        self.assertEqual(bincache.cmd_build([str(d / "bindings/build_x.sh")], env), 0)
        self.assertTrue(marker.exists())
        # the shard filter is not a key input
        self.assertNotIn("MOJOLEARN_BINCACHE_SHARD_ONLY", bincache.build_env(env))

    def test_the_merged_host_build_is_its_own_shard_entry(self):
        # bindings/merged_build.sh host runs under MOJOLEARN_NUMERIC_MODE=identical, like the identical tier;
        # a merged build is one group (--group <stem>, bindings/linux/build_sets.sh pool_jobs)
        self.assertEqual(bincache.shard_entry("identical", "bindings/merged_build.sh", ["host"]), "host:merged_build.sh")
        self.assertEqual(bincache.shard_entry("identical", "bindings/merged_build.sh", ["gpu"]),
                         "identical:merged_build.sh")
        self.assertEqual(bincache.shard_entry("identical", "bindings/merged_build.sh",
                                              ["host", "--group", "_mojolearn_native_x_host"]),
                         "host:merged_build.sh:_mojolearn_native_x_host")
        self.assertEqual(bincache.shard_entry("fast", "bindings/merged_build.sh", ["gpu", "--group", "_mojolearn_native"]),
                         "fast:merged_build.sh:_mojolearn_native")
        self.assertEqual(bincache.shard_entry("fast", "bindings/build_x.sh", []), "fast:build_x.sh")
        d = Path(tempfile.mkdtemp())
        (d / "bindings").mkdir()
        marker = d / "ran"
        (d / "bindings/merged_build.sh").write_text('echo "$1" >> %s\n' % marker)
        env = dict(os.environ, MOJOLEARN_BINCACHE="0", MOJOLEARN_NUMERIC_MODE="identical",
                   MOJOLEARN_BINCACHE_SHARD_ONLY="host:merged_build.sh")
        self.assertEqual(bincache.cmd_build([str(d / "bindings/merged_build.sh"), "gpu"], env), 0)
        self.assertFalse(marker.exists())
        self.assertEqual(bincache.cmd_build([str(d / "bindings/merged_build.sh"), "host"], env), 0)
        self.assertEqual(marker.read_text().split(), ["host"])
        # one group of a directory: the shard runs only its own group
        marker.unlink()
        env["MOJOLEARN_BINCACHE_SHARD_ONLY"] = "host:merged_build.sh:_g1"
        self.assertEqual(bincache.cmd_build([str(d / "bindings/merged_build.sh"), "host", "--group", "_g2"], env), 0)
        self.assertFalse(marker.exists())
        self.assertEqual(bincache.cmd_build([str(d / "bindings/merged_build.sh"), "host", "--group", "_g1"], env), 0)
        self.assertEqual(marker.read_text().split(), ["host"])
        # the shard judge on the runner names it the same way
        gha = (ROOT / "tools/gha_release_box.sh").read_text()
        self.assertIn('if args[:1] == ["host"]:', gha)
        self.assertIn('entry += ":" + args[args.index("--group") + 1]', gha)


class Backend(unittest.TestCase):
    def test_github_legs_use_the_cpu_box_layout(self):
        # the default follows the source's layout: github for per-binding (test_release_cpu_box.py)
        self.assertIs(rel.BUILD_BACKENDS["github"], rel.github_legs)
        self.assertEqual(rel.default_build_backend(C), "github")
        ctx = argparse.Namespace(rel=Path(tempfile.mkdtemp()), commit=C)
        legs = rel.github_legs(ctx)
        # sm_80 is the PTX slot, built like any arch (Andrew 2026-10-10), while the release ships it
        self.assertEqual([l.name for l in legs], RELEASE_LEGS)
        for l in legs:
            self.assertEqual(l.command[:3], ["python3", "tools/release_github_build.py", "run"])
            out = Path(l.command[l.command.index("--out") + 1])
            self.assertEqual((l.release_build, l.out_dir), rel.leg_layout(ctx.rel / "legs", "cpu-box", l.name))
            self.assertEqual(out, l.out_dir)
        self.assertIn("github", rel.SELF_OVERLAID)


STUB = r'''#!/usr/bin/env python3
import json, os, shutil, sys
a = sys.argv[1:]
log = os.environ["STUB_LOG"]
open(log, "a").write(json.dumps(a) + "\n")
if a[:1] == ["api"]:
    print("7 .github/workflows/release-linux-build.yml")
elif a[:2] == ["workflow", "run"]:
    tag = [x for x in a if x.startswith("tag=")][0][4:]
    open(os.environ["STUB_TAG"], "w").write(tag)
elif a[:2] == ["run", "list"]:
    tag = open(os.environ["STUB_TAG"]).read()
    print(json.dumps([{"databaseId": 42, "displayTitle": "x [" + tag + "]", "headSha": os.environ["STUB_HEAD"], "url": "u"}]))
elif a[:2] == ["run", "view"]:
    print(json.dumps({"status": "completed", "conclusion": os.environ.get("STUB_CONCLUSION", "success"),
                      "url": "u", "jobs": [{"name": "assemble sm_89", "conclusion": os.environ.get("STUB_CONCLUSION", "success"),
                      "startedAt": "2026-09-27T00:00:00Z", "completedAt": "2026-09-27T00:10:00Z", "url": "j"}]}))
elif a[:2] == ["run", "download"]:
    if os.environ.get("STUB_NO_ARTIFACT"):
        sys.exit(1)
    if a[a.index("-n") + 1] == "host-build":
        shutil.copytree(os.environ["STUB_HOST_ART"], a[a.index("-D") + 1], dirs_exist_ok=True)
    else:
        shutil.copytree(os.environ["STUB_ART"], os.path.join(a[a.index("-D") + 1], "leg"))
else:
    sys.exit(3)
'''


class Run(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        art = self.d / "art"
        sets = art / "cuda-sm_89/release-build/build/sets/cuda/sm_89"
        (sets / "identical").mkdir(parents=True)
        (sets / "identical/_mojolearn_x.so").write_bytes(b"x")
        (sets / ".libs").mkdir()
        (sets / ".libs/libR.so").write_bytes(b"r")
        (sets / "manifest.json").write_text(json.dumps({"staged_libs": [
            {"name": "libR.so", "sha256": hashlib.sha256(b"r").hexdigest()}]}))
        proof = dict(complete=True, build_exit=0, source_commit=C,
                     extensions={"mojolearn/cuda/sm_89/identical/_mojolearn_x.so": hashlib.sha256(b"x").hexdigest()},
                     host_extension={})
        (art / "cuda-sm_89/release-build/build/build-provenance.json").write_text(json.dumps(proof))
        (art / "GHA").mkdir()
        gh = self.d / "gh"
        gh.write_text(STUB)
        gh.chmod(0o755)
        self.env = dict(STUB_LOG=str(self.d / "log"), STUB_TAG=str(self.d / "tag"), STUB_ART=str(art))
        self.old = {k: os.environ.get(k) for k in self.env}
        os.environ.update(self.env)
        self.gh, rgb.GH = rgb.GH, str(gh)
        self.tooling = rgb.tooling_ref
        rgb.tooling_ref = lambda ref, recorded="": ("lane/x", "h" * 40)
        os.environ["STUB_HEAD"] = "h" * 40

    def tearDown(self):
        rgb.GH, rgb.tooling_ref = self.gh, self.tooling
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for k in ("STUB_HEAD", "STUB_NO_ARTIFACT", "STUB_CONCLUSION"):
            os.environ.pop(k, None)

    def run_(self):
        return rgb.main(["run", "--commit", C, "--arch", "sm_89", "--out", str(self.d / "out"), "--no-bincache",
                         "--poll", "0"])

    def test_dispatch_wait_download_verify(self):
        self.assertEqual(self.run_(), 0)
        calls = [json.loads(l) for l in (self.d / "log").read_text().splitlines()]
        wr = next(c for c in calls if c[:2] == ["workflow", "run"])
        self.assertEqual(wr[2], "7")
        self.assertIn("commit=" + C, wr)
        self.assertIn("map_url=", wr)
        self.assertIn("sets=sm_89", wr)
        self.assertIn("modes=identical", wr)
        self.assertIn("host_donor_url=", wr)
        self.assertTrue((self.d / "out/cuda-sm_89/release-build/build/build-provenance.json").is_file())
        self.assertIn("TREE OK", (self.d / "out/GHA/summary.txt").read_text())
        self.assertIn("assemble sm_89\tsuccess", (self.d / "out/GHA/jobs.tsv").read_text())

    def test_a_tree_the_proof_does_not_name_is_refused(self):
        (Path(self.env["STUB_ART"]) / "cuda-sm_89/release-build/build/sets/cuda/sm_89/identical/_mojolearn_x.so").write_bytes(b"y")
        self.assertEqual(self.run_(), 1)
        self.assertIn("TREE REFUSED", (self.d / "out/GHA/summary.txt").read_text())

    def test_compile_only_collects_archives_without_admitting_a_complete_build(self):
        original = rgb.gh
        def gh(*args):
            if args[:2] == ("run", "download") and "--pattern" in args:
                dest = Path(args[args.index("--dir") + 1]) / "shard-sm_89-0/shard/0/hot"
                dest.mkdir(parents=True)
                (dest / "retained.tar.gz").write_bytes(b"retained archive fixture")
                return ""
            return original(*args)
        def download(run, name, out, failed, conclusion=None):
            self.assertEqual(name, "plan")
            out.mkdir(parents=True)
            (out / "plan.json").write_text(json.dumps(dict(compile_only=True, compile_groups="device",
                matrix=dict(include=[dict(arch="sm_89", only=IDENTICAL[0])]))))
        with unittest.mock.patch.object(rgb, "gh", gh), unittest.mock.patch.object(rgb, "download", download), \
             unittest.mock.patch.object(rgb, "verify_tree", side_effect=AssertionError("must not admit a partial tree")):
            rc = rgb.main(["run", "--commit", C, "--arch", "sm_89", "--out", str(self.d / "out"),
                           "--no-bincache", "--compile-groups", "device", "--poll", "0"])
        self.assertEqual(rc, 0)
        report = json.loads((self.d / "out/GHA/compile-only.json").read_text())
        self.assertFalse(report["complete_build"])
        self.assertFalse(report["runtime_qualified"])
        self.assertEqual(report["expected_groups"], [IDENTICAL[0]])
        self.assertEqual(len(report["archives"]), 1)

    def test_a_set_without_its_runtime_closure_is_refused(self):
        (Path(self.env["STUB_ART"]) / "cuda-sm_89/release-build/build/sets/cuda/sm_89/.libs/libR.so").unlink()
        self.assertEqual(self.run_(), 1)
        self.assertIn(".libs/libR.so", (self.d / "out/GHA/summary.txt").read_text())

    def test_no_artifact_names_the_failed_job(self):
        os.environ["STUB_NO_ARTIFACT"] = "1"
        os.environ["STUB_CONCLUSION"] = "failure"
        with self.assertRaisesRegex(SystemExit, "assemble sm_89 \\(failure\\)"):
            self.run_()

    def test_the_release_modes_reach_the_dispatch(self):
        os.environ["MOJOLEARN_RELEASE_MODES"] = "fast identical"
        try:
            self.assertEqual(self.run_(), 0)
        finally:
            os.environ.pop("MOJOLEARN_RELEASE_MODES")
        calls = [json.loads(l) for l in (self.d / "log").read_text().splitlines()]
        self.assertIn("modes=fast identical", next(c for c in calls if c[:2] == ["workflow", "run"]))

    def host_art(self, commit=C, data=b"h"):
        h = self.d / "host-art"
        (h / "set/host").mkdir(parents=True, exist_ok=True)
        (h / "set/host/_mojolearn_native_host.so").write_bytes(b"h")
        proof = dict(schema="mojolearn.linux.host-build.v1", complete=True, build_exit=0, source_commit=commit,
                     host_extension={"mojolearn/cpu/host/_mojolearn_native_host.so": hashlib.sha256(data).hexdigest()})
        (h / "host-build-proof.json").write_text(json.dumps(proof))
        os.environ["STUB_HOST_ART"] = str(h)

    def test_the_host_producer_is_downloaded_and_verified(self):
        self.host_art()
        try:
            rc = rgb.main(["run", "--commit", C, "--arch", "sm_89", "--host", "--out", str(self.d / "out"),
                           "--no-bincache", "--poll", "0"])
        finally:
            os.environ.pop("STUB_HOST_ART")
        self.assertEqual(rc, 0)
        calls = [json.loads(l) for l in (self.d / "log").read_text().splitlines()]
        self.assertIn("sets=sm_89 host", next(c for c in calls if c[:2] == ["workflow", "run"]))
        summary = (self.d / "out/GHA/summary.txt").read_text()
        self.assertIn("HOST OK", summary)
        self.assertIn("retained_release_composition.py", summary)

    def test_a_host_the_proof_does_not_name_is_refused(self):
        self.host_art(data=b"other")
        try:
            rc = rgb.main(["run", "--commit", C, "--arch", "sm_89", "--host", "--out", str(self.d / "out"),
                           "--no-bincache", "--poll", "0"])
        finally:
            os.environ.pop("STUB_HOST_ART")
        self.assertEqual(rc, 1)
        self.assertIn("HOST REFUSED", (self.d / "out/GHA/summary.txt").read_text())

    def test_host_only_needs_a_donor(self):
        with self.assertRaisesRegex(SystemExit, "host-donor"):
            rgb.main(["run", "--commit", C, "--host", "--out", str(self.d / "o3"), "--no-bincache"])

    def test_amd_refuses_to_build_cold(self):
        with self.assertRaisesRegex(SystemExit, "allow-cold-amd"):
            rgb.main(["run", "--commit", C, "--arch", "gfx942", "--out", str(self.d / "o2"), "--no-bincache"])
        # the opt-in MI350 set (lane amd-gfx950-1) is AMD codegen too: the same refusal
        with self.assertRaisesRegex(SystemExit, "gfx950 without the binding cache.*allow-cold-amd"):
            rgb.main(["run", "--commit", C, "--arch", "gfx950", "--out", str(self.d / "o4"), "--no-bincache"])


class StatusReadRecovery(unittest.TestCase):
    def test_transient_read_recovers_without_dispatch(self):
        done = dict(status="completed", conclusion="success", jobs=[])
        with unittest.mock.patch.object(rgb, "gh", side_effect=[
                RuntimeError("error connecting to api.github.com"), json.dumps(done)]) as gh, \
                unittest.mock.patch.object(rgb.time, "sleep"):
            self.assertEqual(rgb.wait_run(123, 1, 60), done)
        self.assertEqual(gh.call_count, 2)
        self.assertTrue(all(call.args[:3] == ("run", "view", "123") for call in gh.call_args_list))

    def test_persistent_or_nontransient_errors_still_fail(self):
        # a network error is retried until the next wait would pass the run's deadline (1 min here); a 404 is not
        # retried. HTTP 403/429 quota refusals are retried (tools/test_release_candidate_controller.py).
        for message, count in (("error connecting to api.github.com", 2), ("HTTP 404 not found", 1)):
            with self.subTest(message=message), \
                    unittest.mock.patch.object(rgb, "gh", side_effect=RuntimeError(message)) as gh, \
                    unittest.mock.patch.object(rgb.time, "sleep"), \
                    self.assertRaisesRegex(RuntimeError, message):
                rgb.wait_run(123, 1, 60)
            self.assertEqual(gh.call_count, count)



class HostGroupsOneOwner(unittest.TestCase):
    """Finding 3 of the 0.8.66 release state: every leg compiled the
    vendor-neutral host groups under ONE key and the last promote won. Only
    HOST_GROUPS_OWNER's host-group archives reach the binding cache."""

    HOST = dict(schema=bincache.SCHEMA, script="bindings/merged_build.sh",
                args=["host", "--group", "_mojolearn_native_series_host"], build_env={},
                merged=[dict(dir="host", stem="_mojolearn_native_series_host")])
    GPU = dict(schema=bincache.SCHEMA, script="bindings/merged_build.sh",
               args=["gpu", "--group", "_mojolearn_native_identical"], build_env={},
               merged=[dict(dir="identical", stem="_mojolearn_native_identical")])

    def leg_out(self, td):
        gha = Path(td) / "GHA" / "bincache"
        (gha / "keys").mkdir(parents=True)
        rows, hot = [], []
        for slot, fields in (("000", self.HOST), ("001", self.GPU)):
            key = bincache.key_of(fields)
            (gha / "keys" / (key + ".json")).write_text(json.dumps(fields))
            rows.append("leg1\t%s\t%s/none/img/%s.tar.gz\t%s\tsabotage=0" % (slot, bincache.OBJECT_PREFIX, key, key))
            hot.append("%s\t%s" % (key, hashlib.sha256(b"x").hexdigest()))
        (gha / "uploads.tsv").write_text("\n".join(rows) + "\n")
        (gha / "hot_sha256.tsv").write_text("\n".join(hot) + "\n")
        return bincache.key_of(self.HOST), bincache.key_of(self.GPU)

    def promote(self, arch):
        staged = {}

        def fake_get(url, dest, tries=4):
            Path(dest).write_bytes(b"x")
            return 200

        def fake_run(cmd, **kw):
            staged["rows"] = (Path(cmd[-1]) / "uploads.tsv").read_text()
            return subprocess.CompletedProcess(cmd, 0, "  promoted x\nBINCACHE PROMOTED 1 refused_or_failed=0 "
                                               "already_same=0 conflicts=0\n", "")

        with tempfile.TemporaryDirectory() as td:
            host_key, gpu_key = self.leg_out(td)
            with unittest.mock.patch.object(bincache, "http_get", fake_get), \
                    unittest.mock.patch.object(bincache, "presign", lambda *a, **k: "https://example.invalid/x"), \
                    unittest.mock.patch.object(rgb.subprocess, "run", fake_run):
                line = rgb.promote(td, {"R2_BUCKET": "b"}, arch)
            log = (Path(td) / "GHA" / "promote.log").read_text()
        return line, staged["rows"], log, host_key, gpu_key

    def test_the_owner_is_sm_89(self):
        self.assertEqual(rgb.HOST_GROUPS_OWNER, "sm_89")
        self.assertEqual(rgb.host_groups_role("sm_89"), "owner")
        for arch in ("sm_80", "gfx942", "sm_90a"):
            self.assertEqual(rgb.host_groups_role(arch), "fetch")

    def test_a_non_owner_leg_promotes_its_device_archives_but_not_the_host_groups(self):
        line, rows, log, host_key, gpu_key = self.promote("gfx942")
        self.assertIn(gpu_key, rows)
        self.assertNotIn(host_key, rows)
        self.assertIn("1 host-group uploads left to the sm_89 leg", line)
        self.assertIn("not promoted (host groups belong to the sm_89 leg)", log)

    def test_the_owner_leg_promotes_both(self):
        line, rows, log, host_key, gpu_key = self.promote("sm_89")
        self.assertIn(gpu_key, rows)
        self.assertIn(host_key, rows)
        self.assertNotIn("left to the", line)
        self.assertTrue(line.startswith("BINCACHE PROMOTED 1"), line)

    def test_a_conflict_line_reaches_the_leg_summary(self):
        def fake_run(cmd, **kw):
            return subprocess.CompletedProcess(cmd, 4, "  BINCACHE CONFLICT key=abc at d holds different bytes\n"
                                               "BINCACHE PROMOTED 0 refused_or_failed=0 already_same=0 conflicts=1\n", "")
        with tempfile.TemporaryDirectory() as td:
            self.leg_out(td)
            with unittest.mock.patch.object(bincache, "http_get", lambda u, d, tries=4: Path(d).write_bytes(b"x") and 200), \
                    unittest.mock.patch.object(bincache, "presign", lambda *a, **k: "https://example.invalid/x"), \
                    unittest.mock.patch.object(rgb.subprocess, "run", fake_run):
                line = rgb.promote(td, {"R2_BUCKET": "b"}, "sm_89")
        self.assertTrue(line.startswith("BINCACHE PROMOTED 0"), line)
        self.assertIn("BINCACHE CONFLICT key=abc", line)

    def test_the_plan_names_each_sets_role(self):
        with unittest.mock.patch.object(rgb, "check_counts", lambda src, builds, modes=None: None):
            doc = rgb.build_plan(merged_source(), ["sm_80"], 6)
        self.assertEqual(doc["host_groups"], dict(owner="sm_89", roles={"sm_80": "fetch"}))
        with unittest.mock.patch.object(rgb, "check_counts", lambda src, builds, modes=None: None):
            doc = rgb.build_plan(merged_source(), ["sm_89", "host"], 6)
        self.assertEqual(doc["host_groups"]["roles"], {"sm_89": "owner"})


class BuildFailuresByName(unittest.TestCase):
    """A red leg names each failed build by binding, tier and arch with its first compiler error lines (lane
    xcc-retire-1, 2026-11-27: what only the release's cross-compile check gave before)."""

    def logs(self, root, files):
        d = Path(root) / "shard" / "3" / "report" / "build_logs"
        d.mkdir(parents=True)
        for name, text in files.items():
            (d / name).write_text(text)

    def test_failed_logs_are_named_and_passing_ones_are_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.logs(tmp, {
                "identical_merged_nn_conv.log": "start x\n/root/mojolearn/bindings/nn/conv.mojo:12:3: error: no"
                                                "\nnote\nerror: two\nend 2026 FAILED\n",
                "identical_build_svm.log": "start x\nTIMEOUT after 1200s (x)\nend 2026 FAILED\n",
                "host_merged_h1.log": "start x\ncompiling\nSTALLED: compiler CPU flat at 31 s for 240 s, no new output"
                                      " (RELEASE_BINDING_STALL_SECONDS); stopping\nend 2026 FAILED\n",
                "identical_merged_ok.log": "start x\nerror: printed but passed\nend 2026 OK\n"})
            rows = rgb.build_failures([tmp, tmp], "cuda-sm_89")
        self.assertEqual(len(rows), 3, rows)
        conv = next(r for r in rows if "nn_conv" in r)
        self.assertTrue(conv.startswith("BUILD FAILED cuda-sm_89 identical merged group nn_conv: "), conv)
        self.assertIn("bindings/nn/conv.mojo:12:3: error: no | error: two", conv)
        self.assertNotIn("/root/", conv)
        svm = next(r for r in rows if "svm" in r)
        self.assertIn("identical bindings/build_svm.sh: TIMEOUT after 1200s", svm)
        stalled = next(r for r in rows if "h1" in r)
        self.assertIn("host merged group h1: STALLED: compiler CPU flat", stalled)

    def test_failed_shards_are_downloaded_and_bystanders_are_not(self):
        failed = [("shard cuda-sm_89 3 identical:merged_build.sh:nn_conv", "failure", "", "", 0, "u3"),
                  ("shard cuda-sm_89 4 identical:merged_build.sh:x", "cancelled", "", "", 0, "u4"),
                  ("shard cuda-sm_89 5 identical:merged_build.sh:y", "failure", "", "", 0, "u5")]
        got = []

        def fake_download(run_id, name, out, failed_, conclusion=None):
            got.append(name)
            if name.endswith("-5"):
                Path(out).mkdir(parents=True)
                return
            self.logs(out, {"identical_merged_nn_conv.log": "start\nx.mojo:1:1: error: boom\nend t FAILED\n"})

        with tempfile.TemporaryDirectory() as tmp, unittest.mock.patch.object(rgb, "download", fake_download):
            rows = rgb.failed_shard_findings(7, "sm_89", "cuda-sm_89", failed, Path(tmp) / "failed-shards")
            gha = Path(tmp) / "GHA"
            with unittest.mock.patch.object(rgb, "say", lambda m: None):
                rgb.write_build_failures(gha, rows)
            again = rgb.leg_build_failures("cuda-sm_89", Path(tmp))
        self.assertEqual(got, ["shard-sm_89-3", "shard-sm_89-5"])
        self.assertEqual(rows[0], "BUILD FAILED cuda-sm_89 identical merged group nn_conv: x.mojo:1:1: error: boom")
        self.assertIn("shard cuda-sm_89 5", rows[1])
        self.assertIn("no failed binding log", rows[1])
        self.assertEqual(again, rows, "the json and the shard logs are counted once")

if __name__ == "__main__":
    unittest.main()
