"""Tooling tests for the verify smoke's GPU mode (lane gpu-smoke, 2026-11-25): tools/ops/wheel_verify_smoke.py (the
lane units on both sides, the per-side record check that never hides a lane, the GPU worker cap, the plan header),
tools/ops/wheel_verify_smoke.sh (SMOKE_SIDE=gpu install refusals) and the GPU smoke lines tools/release.py candidate
prints. Pure Python and bash on temp dirs: nothing is installed, compiled or dispatched; no mojolearn import."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
sys.path.insert(0, str(ROOT / "tools"))
import wheel_verify_smoke as smoke   # noqa: E402

SMOKE_SH = ROOT / "tools" / "ops" / "wheel_verify_smoke.sh"
JOB = ROOT / "tools" / "ops" / "gpu_smoke_job.sh"


def _document(cells, side):
    return {"cells": cells, "partial_column": True, "complete": True, "side": side,
            "repeats": 1, "mode": "identical", "parts_collected": []}

def _record(path, cells):
    Path(path).write_text(json.dumps(_document(cells, "gpu" if ".gpu." in str(path) else "cpu")))

OK = {"verdict": "STABLE", "hashes": ["ab" * 8]}
NA = {"verdict": "N/A", "hashes": ["n/a:one-sided: no CPU implementation: GPU only"]}
for cell in (OK, NA):
    for part in ("infer", "model", "batch"):
        cell[part], cell[part + "_verdict"] = cell["hashes"], cell["verdict"]
REFUSED = {"verdict": "REFUSED", "error": "the GPU side did not read a device-resident input in place"}
NOT_RUN = {"verdict": "REFUSED", "error": "not run after interruption: 3 consecutive cell workers crashed"}


class LaneUnits(unittest.TestCase):
    def test_gpu_lane_runs_both_sides_on_its_vendor(self):
        argv = smoke.lane_argv("py", "ols", Path("/j"), True, "cuda")
        self.assertIn("--side", argv)
        self.assertEqual(argv[argv.index("--side") + 1], "both")
        self.assertEqual(argv[argv.index("--require-backend") + 1], "cuda")    # never forced to cpu on a GPU install
        self.assertEqual(argv[argv.index("--json") + 1], "/j/ols.gpu.json")
        self.assertEqual(argv[argv.index("--cpu-json") + 1], "/j/ols.cpu.json")
        self.assertIn("--fail-on-refused", argv)
        self.assertIn("--no-batch", argv)                                       # partial_column: never a record

    def test_cpu_lane_unchanged(self):
        argv = smoke.lane_argv("py", "ols", Path("/j"), False, "cpu")
        self.assertEqual(argv[argv.index("--require-backend") + 1], "cpu")
        self.assertNotIn("--side", argv)
        self.assertEqual(argv[argv.index("--json") + 1], "/j/ols.json")
        self.assertEqual(argv[:4], ["py", "-I", "-m", "mojolearn._identity_break"])


class SideStates(unittest.TestCase):
    def test_record_cannot_shorten_the_requested_smoke_profile(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lane.gpu.json"
            data = _document({"lane/base": OK}, "gpu")
            data['parts_omitted'] = ['batch', 'rlpair']
            p.write_text(json.dumps(data))
            self.assertEqual(smoke.side_state(p, {}, "gpu", "lane", ["ragged"])[0], "invalid")
            data["cells"]["lane/base"] = dict(OK, ragged=["ab" * 8], ragged_verdict="STABLE")
            data['parts_collected'] = ['ragged']
            p.write_text(json.dumps(data))
            self.assertEqual(smoke.side_state(p, {}, "gpu", "lane", ["ragged"])[0], "ok")

    def test_lane_scope_requires_its_own_finished_record_and_probes(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lane.gpu.json"
            data = _document({"lane/base": OK}, "gpu")
            for changes in ({"complete": False}, {"side": "cpu"}, {"cells": {"other/base": OK}},
                            {"parts_collected": ["ragged"]}, {"repeats": 2},
                            {"cells": {"lane/base": {"verdict": "STABLE", "hashes": ["ab" * 8]}}}):
                with self.subTest(changes=changes):
                    p.write_text(json.dumps(dict(data, **changes)))
                    self.assertEqual(smoke.side_state(p, {}, "gpu", "lane")[0], "invalid")

    def test_whole_side_na_requires_the_installed_declaration(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "lane.json"
            _record(path, {"lane/base": NA})
            declared = {"cpu": NA["hashes"][0], "gpu": None}
            self.assertEqual(smoke.side_state(path, declared, "cpu")[0], "n/a")
            self.assertEqual(smoke.side_state(path, declared, "gpu")[0], "invalid")
            _record(path, {"lane/base": dict(OK, verdict="N/A", hashes=NA["hashes"])})
            self.assertEqual(smoke.side_state(path, declared, "gpu")[0], "invalid")
            _record(path, {"lane/base": OK})
            self.assertEqual(smoke.side_state(path, declared, "cpu")[0], "invalid")

    def test_states(self):
        with tempfile.TemporaryDirectory() as td:
            cases = {"ok": {"a/base": OK}, "n/a": {"a/base": NA}, "refused": {"a/base": OK, "b/base": REFUSED},
                     "not-run": {"a/base": NOT_RUN}, "missing": {}}
            for want, cells in cases.items():
                p = Path(td) / "x.json"
                _record(p, cells)
                self.assertEqual(smoke.side_state(p)[0], want, cells)
            self.assertEqual(smoke.side_state(Path(td) / "absent.json")[0], "missing")
            (Path(td) / "bad.json").write_text("{")
            self.assertEqual(smoke.side_state(Path(td) / "bad.json")[0], "missing")

    def test_failed_probes_and_malformed_cells_fail_the_side(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "x.json"
            for cell, state in (
                (dict(OK, batch_verdict="BATCH_MOVED"), "divergent"),
                (dict(OK, model_verdict="RELOAD-MOVED"), "divergent"),
                (dict(OK, probe_error="model probe failed"), "refused"),
                (dict(OK, model_verdict="REFUSED"), "refused"),
                (dict(OK, verdict="unexpected"), "invalid"),
                (dict(OK, hashes=["corrupt"]), "invalid"), (dict(NA, hashes=[""]), "invalid"),
                ({"verdict": "STABLE"}, "invalid"), (dict(OK, infer=[]), "invalid"),
                ({}, "invalid"), (None, "invalid"),
            ):
                with self.subTest(cell=cell):
                    _record(path, {"x/base": cell})
                    self.assertEqual(smoke.side_state(path)[0], state)

    def test_check_fails_a_lane_missing_a_side_or_refused_but_not_one_sided(self):
        with tempfile.TemporaryDirectory() as td:
            j = Path(td)
            _record(j / "gpuonly.gpu.json", {"gpuonly/base": OK})
            _record(j / "gpuonly.cpu.json", {"gpuonly/base": NA})                # declared one-sided: n/a, passes
            _record(j / "refgpu.gpu.json", {"refgpu/base": REFUSED})
            _record(j / "refgpu.cpu.json", {"refgpu/base": OK})
            _record(j / "nogpu.cpu.json", {"nogpu/base": OK})                    # its GPU side never wrote a record
            _record(j / "moved.gpu.json", {"moved/base": OK})
            _record(j / "moved.cpu.json", {"moved/base": {"verdict": "DIVERGENT", "oracle_errors": ["wrong bytes"]}})
            check = smoke.lane_check(j, True)
            self.assertRegex(check("moved"), "cpu side divergent.*wrong bytes")
            self.assertIsNone(check("gpuonly"))
            self.assertIn("gpu side refused", check("refgpu"))
            self.assertIn("gpu side missing", check("nogpu"))


class PoolNeverHidesALane(unittest.TestCase):
    """A lane that crashed, one whose record holds never-run cells, and one that exited 0 without a GPU record are
    all failures, and every listed lane has a row per side in SIDES.tsv (item 4: no stop hides a lane)."""

    def test_pool(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            jdir = out / "lanes" / "json"
            jdir.mkdir(parents=True)

            def writer(lane, gpu_cells, cpu_cells, rc=0, crash=False):
                code = ("import json, os, signal, sys\n"
                        f"g, c = {gpu_cells!r}, {cpu_cells!r}\n"
                        f"if g is not None: open({str(jdir / (lane + '.gpu.json'))!r}, 'w').write({json.dumps(_document(gpu_cells,'gpu'))!r})\n"
                        f"if c is not None: open({str(jdir / (lane + '.cpu.json'))!r}, 'w').write({json.dumps(_document(cpu_cells,'cpu'))!r})\n"
                        + ("os.kill(os.getpid(), signal.SIGKILL)\n" if crash else f"sys.exit({rc})\n"))
                return (lane, [sys.executable, "-c", code])
            units = [writer("good", {"good/base": OK}, {"good/base": OK}),
                     writer("onesided", {"onesided/base": OK}, {"onesided/base": NA}),
                     writer("silent", None, {"silent/base": OK}),                  # rc 0, no GPU record
                     writer("stopped", {"stopped/base": NOT_RUN}, {"stopped/base": OK}),
                     writer("crashed", None, None, crash=True)]
            args = argparse.Namespace(out=str(out), jobs=2, memory_from="", gpu=False, gpu_mb_per_worker=2048)
            rc = smoke.run_pool("lanes", units, args, str(td), dict(os.environ), 60,
                                check=smoke.lane_check(jdir, True))
            self.assertEqual(rc, 1)
            rows = dict((line.split("\t")[0], line.split("\t")[2])
                        for line in (out / "lanes" / "results.tsv").read_text().splitlines()[1:])
            self.assertEqual(rows["good"], "ok")
            self.assertEqual(rows["onesided"], "ok")
            self.assertEqual(rows["silent"], "failed")
            self.assertEqual(rows["stopped"], "failed")
            self.assertEqual(rows["crashed"], "crash")
            smoke.sides_report(str(out), jdir, [u for u, _ in units], True)
            sides = (out / "lanes" / "SIDES.tsv").read_text().splitlines()[1:]
            self.assertEqual(len(sides), 10)                                       # 5 lanes x 2 sides, none left out
            summary = (out / "SUMMARY.txt").read_text()
            self.assertIn("lanes rc=1 units=5 failed=3", summary)
            self.assertIn("lanes sides: gpu ok=2 n/a=0 refused=0 not-run=1 missing=2", summary)
            self.assertIn("cpu ok=3 n/a=1", summary)


class GpuPlan(unittest.TestCase):
    def test_worker_cap(self):
        info = dict(name="NVIDIA L40S", driver="595", total_mb=46068, free_mb=45000, tool="nvidia-smi")
        self.assertEqual(smoke.gpu_worker_cap(info, 2048), 19)
        self.assertEqual(smoke.gpu_worker_cap(dict(info, free_mb=100), 2048), 1)
        self.assertIsNone(smoke.gpu_worker_cap(None, 2048))
        self.assertGreaterEqual(smoke.cores(), 1)

    def test_plan_header_without_a_gpu_tool(self):
        env = dict(os.environ, PATH="/usr/bin:/bin")
        p = subprocess.run([sys.executable, str(ROOT / "tools/ops/wheel_verify_smoke.py"), "plan", "--gpu"],
                           capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("# allocation cores=", p.stdout)
        self.assertIn("# parallel plan:", p.stdout)

    def test_plan_header_with_a_gpu(self):
        with tempfile.TemporaryDirectory() as td:
            fake = Path(td) / "nvidia-smi"
            fake.write_text("#!/bin/sh\necho 'NVIDIA L40S, 595.112.07, 46068, 45000'\n")
            fake.chmod(0o755)
            env = dict(os.environ, PATH=f"{td}:/usr/bin:/bin")
            p = subprocess.run([sys.executable, str(ROOT / "tools/ops/wheel_verify_smoke.py"), "plan", "--gpu"],
                               capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("# gpu NVIDIA L40S driver=595.112.07 memory_mb=46068", p.stdout)
            self.assertIn("/ 2048 MB a worker = 19)", p.stdout)


class SmokeShellGpuMode(unittest.TestCase):
    def run_smoke(self, td, wheels, side="gpu"):
        wd = Path(td) / "w"
        wd.mkdir()
        for name in wheels:
            (wd / name).write_bytes(b"x")
        out = Path(td) / "out"
        env = dict(os.environ, SMOKE_SIDE=side, STEPS="install", VENV=str(Path(td) / "v" / "venv"),
                   PATH=f"{td}:/usr/bin:/bin")
        p = subprocess.run(["bash", str(SMOKE_SH), str(wd), str(out)], capture_output=True, text=True, env=env,
                           timeout=120)
        return p, (out / "SUMMARY.txt").read_text()

    def test_gpu_mode_needs_one_plugin_wheel(self):
        with tempfile.TemporaryDirectory() as td:
            p, summary = self.run_smoke(td, ["mojolearn_core-1.0-py3-none-any.whl"])
            self.assertEqual(p.returncode, 1)
            self.assertIn("GPU mode expects exactly one GPU plugin wheel", summary)
            self.assertIn("side=gpu", summary)
            self.assertIn("overall rc=1 failed: install", summary)

    def test_bad_side(self):
        with tempfile.TemporaryDirectory() as td:
            p = subprocess.run(["bash", str(SMOKE_SH), td, td], capture_output=True, text=True, timeout=60,
                               env=dict(os.environ, SMOKE_SIDE="both"))
            self.assertEqual(p.returncode, 2)

    def test_parses(self):
        for f in (SMOKE_SH, JOB):
            p = subprocess.run(["bash", "-n", str(f)], capture_output=True, text=True, timeout=60)
            self.assertEqual(p.returncode, 0, p.stderr)


class FastSmoke(unittest.TestCase):
    """The fast smoke (lane fast-tier-fix-1): its record check and its case table (tools/ops/fast_smoke.py imports
    no mojolearn at module level, so the table is read here without an install)."""

    def test_check_reads_each_case_record(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "ok.json").write_text(json.dumps({"verdict": "ok", "problems": []}))
            (Path(td) / "na.json").write_text(json.dumps({"verdict": "n/a", "problems": []}))
            (Path(td) / "bad.json").write_text(json.dumps({"verdict": "failed", "problems": ["quality 0.4 below"]}))
            check = smoke.fast_check(td)
            self.assertIsNone(check("ok"))
            self.assertIsNone(check("na"))
            self.assertIn("quality 0.4 below", check("bad"))
            self.assertIn("no readable record", check("missing"))

    def test_case_table(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("fast_smoke_by_path", smoke.FAST_TOOL)
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        kinds = {spec["kind"] for spec in tool.CASES.values()}
        self.assertEqual(kinds, {"fit", "refusal"})
        for name, case in tool.CASES.items():
            if case["kind"] == "fit":
                self.assertIn(case["metric"], ("abs", "rel", "agree"), name)
            else:
                self.assertTrue(case["pattern"], name)
        # the documented refusals, each once
        for name in ("refuse-cpu-device", "refuse-host-fast-model", "refuse-digest", "no-fast-byte-lm",
                     "no-fast-training-device-arrays"):
            self.assertEqual(tool.CASES[name]["kind"], "refusal")

    def test_lanes_refuse_a_fast_run(self):
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, SMOKE_NUMERIC_MODE="fast")
            p = subprocess.run([sys.executable, str(ROOT / "tools/ops/wheel_verify_smoke.py"), "lanes", "--python",
                                sys.executable, "--out", td], capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(p.returncode, 1)
            self.assertIn("lanes rc=1 the lanes are identical-mode units", (Path(td) / "SUMMARY.txt").read_text())


class CandidateLines(unittest.TestCase):
    def test_stage_and_submit(self):
        import release_candidate as rc
        lines = rc.gpu_smoke_lines("0.8.67.dev0", "a" * 40)
        self.assertTrue(lines[0].startswith("GPU-SMOKE-STAGE python3 tools/ops/measure_candidate.py stage nvidia "))
        self.assertIn("--source-commit " + "a" * 40, lines[0])
        self.assertIn("--lane gpu-smoke", lines[0])
        self.assertEqual(lines[1], "GPU-SMOKE tools/nvidia_central.sh submit gpu-smoke --cap 45 --results "
                         "box-out/gsmoke-aaaaaaaaaaaa --env GS_WHEEL_DIR=/root/pc-in/aaaaaaaaaaaa/nvidia "
                         "tools/ops/gpu_smoke_job.sh")
        self.assertIn("gpu_smoke_lines(version, a.commit)", (ROOT / "tools/release_candidate.py").read_text())
        self.assertIn("\n# job-preflight:", JOB.read_text())


class AdaptersStep(unittest.TestCase):
    """The adapters step (lane adapter-smoke-1): each extra in its own venv, its units per side, the CPU refusal of
    the framework adapters, and a skip for the extra's own package failing. Nothing is installed here."""

    def test_every_extra_of_the_package_metadata_is_listed(self):
        text = (ROOT / "python" / "pyproject.toml").read_text()
        block = text.split("[project.optional-dependencies]", 1)[1].split("\n[", 1)[0]
        extras = {line.split("=", 1)[0].strip() for line in block.splitlines()
                  if "=" in line and not line.lstrip().startswith("#")}
        # numpy and verify front no adapter; every other extra must be exercised by the step
        self.assertEqual(extras - {"numpy", "verify"}, set(smoke.ADAPTER_EXTRAS))
        tests = ROOT / "python" / "mojolearn" / "tests"
        for extra, spec in smoke.ADAPTER_EXTRAS.items():
            for t in spec["tests"]:
                self.assertTrue((tests / t).is_file(), f"{extra}: {t}")
            for _, tool in spec["checkers"]:
                self.assertTrue((ROOT / "tools" / tool).is_file(), f"{extra}: {tool}")

    def test_vendor_and_index(self):
        self.assertEqual(smoke.adapter_vendor(""), "cpu")
        self.assertEqual(smoke.adapter_vendor("/w/mojolearn_nvidia-1.0-py3-none-any.whl"), "nvidia")
        self.assertEqual(smoke.adapter_vendor("/w/mojolearn_amd-1.0-py3-none-any.whl"), "amd")
        self.assertEqual(smoke.adapter_index_args("anndata", "amd"), [])
        self.assertEqual(smoke.adapter_index_args("torch", "cpu"), ["--extra-index-url", smoke.ADAPTER_TORCH_CPU_INDEX])
        self.assertEqual(smoke.adapter_index_args("torch", "nvidia"), [])
        amd = smoke.adapter_index_args("torch", "amd")
        self.assertEqual(amd[0], "--index-url")
        self.assertIn("rocm", amd[1])
        self.assertEqual(amd[2:], ["--extra-index-url", smoke.PYPI_SIMPLE])

    def test_sides(self):
        self.assertEqual(smoke.adapter_sides(False), [("cpu", {})])
        self.assertEqual(smoke.adapter_sides(True), [("gpu", {}), ("cpu", {"MOJOLEARN_VENDOR": "cpu"})])

    def run_code(self, code):
        # a stand-in `mojolearn` package whose adapter refuses like the product's CPU process
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "mojolearn"
            (pkg / "adapters").mkdir(parents=True)
            (pkg / "__init__.py").write_text("__version__ = '0'\ndef vendor():\n    return 'cpu'\n")
            (pkg / "adapters" / "__init__.py").write_text("")
            (pkg / "adapters" / "torch.py").write_text(
                f"raise ImportError('mojolearn: {smoke.CPU_ADAPTER_REFUSAL}, and this install selected no GPU set')\n")
            (pkg / "adapters" / "other.py").write_text("raise ImportError('mojolearn.adapters.other needs X.')\n")
            (pkg / "adapters" / "fine.py").write_text("")
            return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                                  cwd=td).returncode

    def test_cpu_import_expects_the_documented_refusal(self):
        self.assertEqual(self.run_code(smoke.adapter_import_code("mojolearn.adapters.torch", "cpu", True)), 0)
        self.assertNotEqual(self.run_code(smoke.adapter_import_code("mojolearn.adapters.other", "cpu", True)), 0)
        self.assertNotEqual(self.run_code(smoke.adapter_import_code("mojolearn.adapters.fine", "cpu", True)), 0)
        self.assertEqual(self.run_code(smoke.adapter_import_code("mojolearn.adapters.fine", "cpu", False)), 0)
        # the GPU side of a GPU install must run on a GPU vendor (the stand-in answers cpu)
        self.assertNotEqual(self.run_code(smoke.adapter_import_code("mojolearn.adapters.fine", "gpu", False)), 0)

    def test_a_skip_for_the_extras_own_package_fails(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "u.log"
            log.write_text("SKIPPED [3] test_anndata_adapter.py:20: could not import 'anndata': No module named "
                           "'anndata'\n3 skipped\n")
            self.assertIn("anndata", smoke._adapter_skip_check(log, ("anndata", "mudata")))
            log.write_text("SKIPPED [1] test_torch_native_modes.py:15: Torch is unavailable: boom\n")
            self.assertIn("torch", smoke._adapter_skip_check(log, ("torch", "onnx")))
            log.write_text("SKIPPED [2] t.py:9: needs_gpu: no GPU set\n1 passed\n")
            self.assertIsNone(smoke._adapter_skip_check(log, ("torch", "onnx")))

    def test_pool_runs_each_unit_under_its_own_environment(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            code = "import os, sys; sys.exit(0 if os.environ.get('SIDE_MARK') == sys.argv[1] else 7)"
            units = [("a@gpu", [sys.executable, "-c", code, "gpu"]), ("a@cpu", [sys.executable, "-c", code, "cpu"])]
            envs = {"a@gpu": dict(os.environ, SIDE_MARK="gpu"), "a@cpu": dict(os.environ, SIDE_MARK="cpu")}
            args = argparse.Namespace(out=str(out), jobs=2, memory_from="", gpu=False, gpu_mb_per_worker=2048)
            self.assertEqual(smoke.run_pool("adapters-imports", units, args, str(td), dict(os.environ), 60,
                                            envs=envs), 0)
            self.assertEqual(smoke.run_pool("adapters-imports", units, args, str(td), dict(os.environ), 60), 1)

    def test_default_steps_carry_adapters(self):
        text = SMOKE_SH.read_text()
        self.assertIn("STEPS=${STEPS:-install,imports,selftest,lanes,test-deps,tests,adapters}", text)
        self.assertIn("STEPS=${STEPS:-install,imports,selftest,lanes,frames,test-deps,tests,adapters}", text)
        self.assertIn("STEPS=${STEPS:-install,imports,selftest,fast,test-deps,tests}", text)


if __name__ == "__main__":
    unittest.main()
