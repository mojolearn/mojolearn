"""Tooling tests for the verify smoke's GPU mode (lane gpu-smoke, 2026-11-25): tools/ops/wheel_verify_smoke.py (the
per-unit GPU memory plan, sampler and out-of-memory rerun of lane smoke-gpu-mem-1, the plan header; the old `lanes`
pool and its per-side record checks were deleted with the old harness on 2026-12-08),
tools/ops/wheel_verify_smoke.sh (SMOKE_SIDE=gpu install refusals), the GPU smoke job's submit line and the fast
smoke's case table (tools/ops/fast_smoke.py). Pure Python and bash on temp dirs: nothing is installed, compiled or
dispatched; no mojolearn import."""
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


class GpuPlan(unittest.TestCase):
    def test_unmeasured_default_is_the_measured_upper_tail(self):
        self.assertGreaterEqual(smoke.cores(), 1)
        few = {f"u{i}": (1.0, 100.0, 500.0) for i in range(3)}
        self.assertEqual(smoke.gpu_default_mb(few, 3072)[0], 3072.0)              # too few measured: the fallback
        many = {f"u{i}": (1.0, 100.0, float(100 * (i + 1))) for i in range(20)}  # 100 .. 2000 MB
        many["unmeasured"] = (1.0, 100.0, None)
        mb, how = smoke.gpu_default_mb(many, 3072)
        self.assertEqual(mb, 2000.0 * smoke.GPU_MEM_MARGIN)                      # p95 of 20 = the largest, x1.2
        self.assertIn("20 measured", how)
        self.assertEqual(smoke.reserve_gpu_mb(many, "u4", mb), 500.0 * smoke.GPU_MEM_MARGIN)
        self.assertEqual(smoke.reserve_gpu_mb(many, "unmeasured", mb), mb)
        self.assertEqual(smoke.reserve_gpu_mb(many, "absent", mb), mb)

    def test_gate_admits_by_device_memory_too(self):
        gate = smoke.MemoryGate(budget=10_000.0, gpu_budget=5000.0)
        sizes = {"a": (100.0, 3000.0), "b": (100.0, 3000.0), "c": (100.0, 1500.0), "huge": (100.0, 9000.0)}
        queue = [("a", []), ("b", []), ("c", [])]
        unit, held = gate.take(queue, sizes.get)
        self.assertEqual(unit[0], "a")
        unit, held_c = gate.take(queue, sizes.get)                              # b does not fit beside a; c does
        self.assertEqual(unit[0], "c")
        self.assertEqual([u for u, _ in queue], ["b"])
        self.assertFalse(gate.fits(*sizes["b"]))
        gate.give(held)
        self.assertTrue(gate.fits(*sizes["b"]))
        gate.give(held_c)
        self.assertTrue(gate.fits(*sizes["huge"]))                              # larger than the budget: runs alone
        self.assertTrue(smoke.MemoryGate(None, None).fits(1e12, 1e12))

    def test_plan_reads_gpu_column_by_header(self):
        with tempfile.TemporaryDirectory() as td:
            old = Path(td) / "old.tsv"                                           # committed CPU plan: no GPU column
            old.write_text("unit\trc\tstatus\tseconds\tpeak_rss_mb\nols\t0\tok\t3.5\t195\nx\t0\tok\tbad\t1\n")
            self.assertEqual(smoke.load_plan(old), {"ols": (3.5, 195.0, None)})
            r8 = Path(td) / "r8.tsv"                                             # a results.tsv before this lane
            r8.write_text("unit\trc\tstatus\tseconds\tpeak_rss_mb\tlog\nols\t0\tok\t3.5\t-\tlogs/ols.log\n")
            self.assertEqual(smoke.load_plan(r8), {"ols": (3.5, None, None)})
            new = Path(td) / "new.tsv"
            new.write_text("unit\trc\tstatus\tseconds\tpeak_rss_mb\tpeak_gpu_mb\tlog\n"
                           "ols\t0\tok\t3.5\t195\t812\tlogs/ols.log\ncpu\t0\tok\t1\t90\t-\tlogs/cpu.log\n")
            self.assertEqual(smoke.load_plan(new), {"ols": (3.5, 195.0, 812.0), "cpu": (1.0, 90.0, None)})
            self.assertEqual(smoke.load_plan(Path(td) / "absent.tsv"), {})

    def test_gpu_mode_prefers_the_gpu_plan(self):
        args = argparse.Namespace(memory_from="", gpu=True)
        self.assertTrue(smoke.plan_source(args, "tests").endswith("tests.gpu.tsv"))
        self.assertTrue(smoke.plan_source(argparse.Namespace(memory_from="", gpu=False), "tests")
                        .endswith("tests.tsv"))
        self.assertTrue(smoke.plan_source(args, "fast").endswith("fast.tsv"))      # no fast.gpu.tsv: the one plan
        self.assertEqual(smoke.plan_source(argparse.Namespace(memory_from="/m.tsv", gpu=True), "tests"), "/m.tsv")

    def test_device_oom_texts(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "u.log"
            for text, want in (
                ("CUDA call failed: CUDA_ERROR_OUT_OF_MEMORY (out of memory)", True),
                ("hipErrorOutOfMemory: out of memory", True),
                ("Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)", True),
                ("MemoryError", False), ("std::bad_alloc", False), ("AssertionError: 1 != 2", False)):
                log.write_text(text)
                self.assertEqual(smoke.device_oom(log), want, text)
            self.assertFalse(smoke.device_oom(Path(td) / "absent.log"))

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
            self.assertIn("device budget 40500 MB (free x 0.9)", p.stdout)
            self.assertIn(f"# parallel plan: {smoke.cores()} worker(s) per pool (the core allocation)", p.stdout)
            self.assertIn("rerun once alone", p.stdout)


class GpuMemoryInThePool(unittest.TestCase):
    """GPU mode: each unit's device peak is sampled into results.tsv, and a unit that fails with the device's
    out-of-memory error is rerun once alone: `retried-alone ok` when it then passes, failed when it fails again; a
    failure without that error is never rerun (a real failure stays red)."""

    def test_pool(self):
        fake_info = dict(name="fake", driver="0", total_mb=10_000, free_mb=10_000, tool="fake")
        real_info, real_pp = smoke.gpu_info, smoke.GpuSampler.per_process
        real_interval = smoke.GPU_SAMPLE_SECONDS
        smoke.gpu_info = lambda: fake_info
        # every running unit's own process holds 700 MB on the fake device
        smoke.GpuSampler.per_process = lambda self: {pid: 700.0 for pid in list(self.running)}
        try:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "out"
                mark = Path(td) / "first-done"
                oom = "print('CUDA call failed: CUDA_ERROR_OUT_OF_MEMORY (out of memory)'); sys.exit(1)"
                units = [
                    ("holds", [sys.executable, "-c", "import time; time.sleep(1.5)"]),
                    # out of memory beside others the first time, passes alone
                    ("flaky", [sys.executable, "-c", "import os, sys\n"
                               f"if not os.path.exists({str(mark)!r}):\n"
                               f"    open({str(mark)!r}, 'w').close(); {oom}\n"]),
                    ("always", [sys.executable, "-c", f"import sys; {oom}"]),               # fails alone too
                    ("real", [sys.executable, "-c", "import sys; print('AssertionError'); sys.exit(1)"]),
                ]
                args = argparse.Namespace(out=str(out), jobs=4, memory_from="", gpu=True, gpu_mb_per_worker=1000)
                smoke.GPU_SAMPLE_SECONDS = 0.1
                rc = smoke.run_pool("lanes", units, args, str(td), dict(os.environ), 60)
                self.assertEqual(rc, 1)
                lines = (out / "lanes" / "results.tsv").read_text().splitlines()
                self.assertEqual(lines[0].split("\t"),
                                 ["unit", "rc", "status", "seconds", "peak_rss_mb", "peak_gpu_mb", "log"])
                rows = {r.split("\t")[0]: r.split("\t") for r in lines[1:]}
                self.assertEqual(rows["holds"][5], "700")                         # sampled into the plan column
                self.assertEqual(smoke.load_plan(out / "lanes" / "results.tsv")["holds"][2], 700.0)
                self.assertEqual(rows["flaky"][2], "ok")
                self.assertEqual(rows["always"][2], "failed")
                self.assertEqual(rows["real"][2], "failed")
                retried = {r.split("\t")[0]: r.split("\t") for r in
                           (out / "lanes" / "RETRIED.tsv").read_text().splitlines()[1:]}
                self.assertEqual(set(retried), {"flaky", "always"})                # never the real failure
                self.assertEqual(retried["flaky"][4], "retried-alone ok")
                self.assertTrue(retried["always"][4].startswith("failed"))
                self.assertTrue((out / "lanes" / retried["flaky"][3]).is_file())  # the first log is kept
                summary = (out / "SUMMARY.txt").read_text()
                self.assertIn("lanes rc=1 units=4 failed=2", summary)
                self.assertIn("flaky retried-alone ok", summary)
                self.assertIn("gpu_sampler=fake", summary)
                self.assertIn("lanes failed: always, real", summary)
        finally:
            smoke.gpu_info, smoke.GpuSampler.per_process = real_info, real_pp
            smoke.GPU_SAMPLE_SECONDS = real_interval

    def test_sampler_gives_a_child_process_to_its_unit(self):
        sampler = smoke.GpuSampler("fake")
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"], start_new_session=True)
        try:
            pid = child.pid
            sampler.begin("unit", pid)
            sampler.per_process = lambda: {pid: 300.0, 999_999_999: 50.0}
            sampler.sample()
            self.assertEqual(sampler.peaks["unit"], 300.0)
            sampler.per_process = lambda: {pid: 200.0}
            sampler.sample()
            self.assertEqual(sampler.peaks["unit"], 300.0)                        # the peak, not the last sample
            sampler.end(child.pid)
            sampler.per_process = lambda: {12345678: 10.0}
            sampler.begin("other", child.pid)
            sampler.sample()
            self.assertEqual(sampler.unmapped, 1)                                 # driver pids outside the namespace
        finally:
            child.kill()
            child.wait()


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

    # (lane verify-in-core round 3: test_case_table read the old package's tools/ops/fast_smoke.py, deleted with it;
    # lane leftovers-tools, 2026-12-09: the tool is written over the C library and its case table is read again here)

    def test_case_table(self):
        import importlib.util
        self.assertTrue(smoke.FAST_TOOL.is_file())
        spec = importlib.util.spec_from_file_location("fast_smoke_cases", smoke.FAST_TOOL)
        fs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fs)   # the module imports the stdlib only; NumPy and mojolearn inside the cases
        fits = {n for n, c in fs.CASES.items() if c["kind"] == "fit"}
        refusals = {n for n, c in fs.CASES.items() if c["kind"] == "refusal"}
        self.assertEqual(refusals, {"refuse-digest", "refuse-byte-lm-chunked-head-apple"})
        # lane dev-cpu-audit (decided item 8): device='cpu' in a GPU library is served (forwarded to the CPU library)
        served = {n for n, c in fs.CASES.items() if c["kind"] == "served"}
        self.assertEqual(served, {"serve-cpu-device", "serve-host-fast-model"})
        self.assertEqual({fs.expectation(fs.CASES[n], "lib") for n in served}, {"served"})
        self.assertEqual(fs.CASES["refuse-byte-lm-chunked-head-apple"]["vendors"], ("metal",))
        self.assertTrue(all(not fs.CASES[n].get("vendors") for n in refusals - {"refuse-byte-lm-chunked-head-apple"}))
        self.assertTrue(all(fs.CASES[n]["metric"] in ("abs", "rel", "agree") for n in fits))
        # every fit case the committed plan measured is still a case (the pool admits a case by its row)
        plan = (ROOT / "tools" / "ops" / "wheel_verify_smoke_plan" / "fast.tsv").read_text().splitlines()[1:]
        self.assertEqual({line.split("\t")[0] for line in plan if line.strip()}, fits)
        # the bands of fast's promise (quality not down), never bits
        self.assertEqual((fs.QUALITY_ABS, fs.QUALITY_REL, fs.AGREE_REL), (0.05, 0.05, 0.01))
        # the smoke calls `list` and `run CASE --json PATH`: both subcommands exist
        text = smoke.FAST_TOOL.read_text()
        self.assertIn('sub.add_parser("list")', text)
        self.assertIn('p = sub.add_parser("run")', text)


class CandidateLines(unittest.TestCase):
    # (lane leftovers-tools, 2026-12-09: the stage / submit lines the old measurement-build driver printed,
    # tools/release_candidate.py gpu_smoke_lines, went with the old release graph; the measurement build is
    # tools/release_capi.py candidate, and the job's own submit line is in its header, checked here)
    def test_the_job_says_how_it_is_submitted_and_preflights(self):
        text = JOB.read_text()
        self.assertIn("tools/nvidia_central.sh submit <lane> --cap 45 --results box-out/gsmoke-<sha12>", text)
        self.assertIn("--env GS_WHEEL_DIR=/root/pc-in/<sha12>/nvidia tools/ops/gpu_smoke_job.sh", text)
        self.assertIn("\n# job-preflight:", text)


class AdaptersStep(unittest.TestCase):
    """The adapters step (lane adapter-smoke-1): each extra in its own venv, its units per side, the CPU refusal of
    the framework adapters, and a skip for the extra's own package failing. Nothing is installed here."""

    def test_every_extra_of_the_package_metadata_is_listed(self):
        # the SHIPPED package (lane verify-in-core round 3: python_capi, installed as `mojolearn`)
        text = (ROOT / "python_capi" / "pyproject.toml").read_text()
        block = text.split("[project.optional-dependencies]", 1)[1].split("\n[", 1)[0]
        extras = {line.split("=", 1)[0].strip() for line in block.splitlines()
                  if "=" in line and not line.lstrip().startswith("#")}
        # numpy, verify and test front no adapter; every other extra must be exercised by the step
        self.assertEqual(extras - {"numpy", "verify", "test"}, set(smoke.ADAPTER_EXTRAS))
        tests = ROOT / "python_capi" / "tests"
        for extra, spec in smoke.ADAPTER_EXTRAS.items():
            for t in spec["tests"]:
                self.assertTrue((tests / t).is_file(), f"{extra}: {t}")
            for _, tool in spec["checkers"]:
                self.assertTrue((ROOT / "tools" / tool).is_file(), f"{extra}: {tool}")

    def test_the_framework_tests_are_their_own_folder_and_only_the_adapters_step_runs_them(self):
        # python_capi/tests/framework/ (its README): every file the adapters step names is there, and the tests step's
        # inventory of the tests root (its own test_*.py) holds none of them, so the base venv never runs them
        from python_test_inventory import inventory
        tests = ROOT / "python_capi" / "tests"
        named = [t for spec in smoke.ADAPTER_EXTRAS.values() for t in spec["tests"]] + list(smoke.MAX_TESTS)
        # (the four helpers' tests: torch 1, anndata 3, mudata 1, max 1; MAX's run in the adapters-max pool)
        self.assertEqual(len(named), 6)
        for t in named:
            self.assertTrue(t.startswith(smoke.FRAMEWORK_TESTS + "/"), t)
            self.assertTrue((tests / t).is_file(), t)
        listed = {p.name for p in inventory(tests)["pytest"]}
        self.assertFalse(listed & {Path(t).name for t in named})
        self.assertTrue((tests / smoke.FRAMEWORK_TESTS / "README.md").is_file())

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

    def test_the_framework_extras_are_listed_and_medimage_is_not(self):
        # lane lost-mechanisms (2026-12-09): the shipped package declares the torch and anndata extras again; medimage
        # is the core's own readers now (no extra); the MAX converter still runs where MAX is installed
        self.assertEqual(sorted(smoke.ADAPTER_EXTRAS), ["anndata", "torch"])
        self.assertEqual(smoke.ADAPTER_EXTRAS["anndata"]["imports"], ("anndata", "mudata"))
        self.assertIn("needs MAX", smoke.IMPORT_ENVIRONMENT["mojolearn.adapters.max"][0])

    def test_sides(self):
        self.assertEqual(smoke.adapter_sides(False), [("cpu", {})])
        self.assertEqual(smoke.adapter_sides(True), [("gpu", {}), ("cpu", {"MOJOLEARN_VENDOR": "cpu"})])

    def run_code(self, code):
        # a stand-in `mojolearn` package with a module that refuses and one that imports
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "mojolearn"
            (pkg / "adapters").mkdir(parents=True)
            (pkg / "__init__.py").write_text("__version__ = '0'\ndef vendor():\n    return 'cpu'\n")
            (pkg / "adapters" / "__init__.py").write_text("")
            (pkg / "adapters" / "other.py").write_text("raise ImportError('mojolearn.adapters.other needs X.')\n")
            (pkg / "adapters" / "fine.py").write_text("")
            return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                                  cwd=td).returncode

    def test_every_module_imports_on_every_side(self):
        # no module refuses by design on the CPU any more (the GPU-only framework adapters were removed, 2026-11-30)
        self.assertNotEqual(self.run_code(smoke.adapter_import_code("mojolearn.adapters.other", "cpu")), 0)
        self.assertEqual(self.run_code(smoke.adapter_import_code("mojolearn.adapters.fine", "cpu")), 0)
        # the GPU side of a GPU install must run on a GPU vendor (the stand-in answers cpu)
        self.assertNotEqual(self.run_code(smoke.adapter_import_code("mojolearn.adapters.fine", "gpu")), 0)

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

    def test_the_tests_step_runs_python_capi_tests_on_the_installed_library(self):
        # audit parity-tests (2026-12-09): the old package's bindings/mojolearn/tests went with it; the tests step runs
        # python_capi/tests against the installed wheel, its children without a library override
        text = SMOKE_SH.read_text()
        tests_line = [line for line in text.splitlines() if line.startswith("want tests &&")]
        self.assertEqual(len(tests_line), 1)
        self.assertIn('--tests-root "$SOURCE_ROOT/python_capi/tests"', tests_line[0])
        self.assertNotIn("--tests-root \"$SOURCE_ROOT/bindings", text)
        self.assertTrue((ROOT / "python_capi" / "tests" / "conftest.py").is_file())
        old = {k: os.environ.get(k) for k in ("MOJOLEARN_LIB_DIR", "MOJOLEARN_LIB_NAME", "MOJOLEARN_RUNTIME_LIB_DIR")}
        try:
            os.environ.update(MOJOLEARN_LIB_DIR="/x", MOJOLEARN_LIB_NAME="mojolearn_core",
                              MOJOLEARN_RUNTIME_LIB_DIR="/r")
            env = smoke.installed_env({"A": "1"})
            self.assertNotIn("MOJOLEARN_LIB_DIR", env)
            self.assertNotIn("MOJOLEARN_LIB_NAME", env)
            # a caller's Mojo runtime directory is still inherited (verify-smoke.yml no longer sets it: lane reuse-probe)
            self.assertEqual(env["MOJOLEARN_RUNTIME_LIB_DIR"], "/r")
            self.assertEqual(env["A"], "1")
            self.assertEqual(smoke.child_env()["MOJOLEARN_LIB_DIR"], "/x")  # the other steps are unchanged
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_default_steps_carry_adapters(self):
        text = SMOKE_SH.read_text()
        # both identical-mode sides: the core verify in place of the old lanes / frames / selftest steps
        # (audit deleted-api-audit P1: the check-model step, `verify --check MODEL`, in every default list)
        # (audit reuse-probe, 2026-12-11: the public command `verify` and `units-load` in every identical list;
        # units-load in the fast list too; audit w591a: tables-tampered, the installed verify refuses altered tables)
        self.assertEqual(text.count(
            "STEPS=${STEPS:-install,imports,core-verify,verify,units-load,check-model,tables-tampered,test-deps,tests,"
            "adapters}"), 2)
        self.assertIn("was altered or cut short", text)
        self.assertIn("could not be read", text)
        self.assertIn("STEPS=${STEPS:-install,imports,units-load,fast,check-model,test-deps,tests}", text)

    def test_the_core_verify_column_runs_in_the_venvs_interpreter(self):
        # lane w483: the column's catalog step builds its check input with numpy (tools/ops/core_verify_catalog.py);
        # in the runner's python3 it answered "No module named 'numpy'" (catalog_rc=1 under a VERIFIED verify). The
        # venv is where the install step put numpy.
        text = SMOKE_SH.read_text()
        block = text[text.index("if want core-verify; then"):text.index("if want verify; then")]
        self.assertIn('PYTHON="$VPY"', block)
        self.assertNotIn('PYTHON="$PY"', block)
        self.assertIn("$INSTALL_SET numpy", text)

    def test_the_runner_keeps_no_budget_of_its_own_and_pypi_before_publication_is_not_a_failure(self):
        # lane w483: a version PyPI does not have yet (404) is not a failed install (the default-scorer probe step
        # ended red). Audit w644a: the runner keeps no budget of its own (was SLOW_MS "4500", the old 2000 ms x 2.25):
        # the one budget is core/verify_documents.mojo VERIFY_TEST_BUDGET_NS, the column tool's default
        wf = (ROOT / ".github" / "workflows" / "verify-smoke.yml").read_text()
        self.assertNotIn("SLOW_MS:", wf)
        probe = wf[wf.index("- name: Default-scorer probe"):wf.index("- name: The smoke")]
        self.assertIn('"https://pypi.org/pypi/mojolearn/$ver/json"', probe)
        self.assertLess(probe.index('if [ "$code" = 404 ]'), probe.index('"mojolearn==$ver"'))
        self.assertIn("pypi_rc=1", probe)
        self.assertTrue(probe.rstrip().endswith('exit "$pypi_rc"'))
        self.assertIn('grep -i mojolearn || true', probe)

    def test_a_red_probe_or_smoke_ends_the_run_red_and_the_smoke_still_runs(self):
        # audit w483a: under `continue-on-error: true` the probe step's red (a published version that fails to install)
        # left the run green, so the release's audit step could not see it; the smoke step runs after it unless the
        # run was cancelled, and keeps going under bash -e to print its verdict, then ends with the smoke's own rc
        wf = (ROOT / ".github" / "workflows" / "verify-smoke.yml").read_text()
        probe = wf[wf.index("- name: Default-scorer probe"):wf.index("- name: The smoke")]
        self.assertNotIn("continue-on-error: true", probe.split("run: |")[0])
        smoke = wf[wf.index("- name: The smoke"):wf.index("- name: SUMMARY.txt")]
        self.assertIn("if: ${{ !cancelled() }}", smoke.split("run: |")[0])
        body = smoke.split("run: |")[1]
        self.assertIn('2>&1 || rc=$?', body)
        self.assertTrue(body.rstrip().endswith('exit "$rc"'))

    def test_the_public_verify_command_runs_from_the_installed_package(self):
        # audit reuse-probe (2026-12-11): the public command `python -m mojolearn verify` of the INSTALLED package
        # (the venv's python -I, no library directory from the environment) and its tamper test run in every smoke.
        # lane w520-c1 (C1): ONCE, in parts: the core-verify step runs it per unit (core_verify_column.sh --installed);
        # the verify step keeps only the lane-list comparison against the installed library's own lane list
        text = SMOKE_SH.read_text()
        core = text[text.index("if want core-verify; then"):text.index("if want verify; then")]
        self.assertIn("--installed", core)
        block = text[text.index("if want verify; then"):text.index("if want units-load; then")]
        self.assertIn('"$VPY" -I -m mojolearn verify --report --json', block)
        self.assertNotIn("--tamper-test", block)
        self.assertNotIn("--json-out", block)
        for var in ("MOJOLEARN_LIB_DIR", "MOJOLEARN_LIB_NAME", "MOJOLEARN_RUNTIME_LIB_DIR", "PYTHONPATH"):
            self.assertIn("-u " + var, block)
        self.assertIn('comm -23 "$DIR/lanes.public" "$DIR/lanes.column"', block)
        self.assertIn('comm -13 "$DIR/lanes.public" "$DIR/lanes.column"', block)
        column = (ROOT / "tools" / "ops" / "core_verify_column.sh").read_text()
        # the installed package's public command with nothing from the environment (lane w526 added the models
        # directory to the scrub: the package hands the core its own)
        self.assertIn('VERIFY_ENV=(env -u PYTHONPATH -u MOJOLEARN_LIB_DIR -u MOJOLEARN_LIB_NAME -u MOJOLEARN_RUNTIME_LIB_DIR\n'
                      '                -u MOJOLEARN_MODELS_DIR)', column)
        self.assertIn('VERIFY_CMD=("$PY" -I -m mojolearn verify)', column)
        self.assertIn('run_verify tamper tamper.log --tamper-test', column)
        self.assertIn('"${VERIFY_CMD[@]}" --units "$u"', column)

    def test_units_load_finds_a_front_without_a_unit_and_units_without_their_list(self):
        # audit reuse-probe (2026-12-11): tools/ops/wheel_units_load.py's plan, on file names only
        import importlib.util
        import tempfile
        spec = importlib.util.spec_from_file_location("wheel_units_load", ROOT / "tools" / "ops" / "wheel_units_load.py")
        ul = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ul)
        with tempfile.TemporaryDirectory() as td:
            lib = Path(td)
            (lib / "libmojolearn_core.so").write_bytes(b"x")
            # the single library: nothing to open, nothing missing
            self.assertEqual(ul.plan(str(lib)), ([], []))
            (lib / "libmojolearn_unit_nbr.so").write_bytes(b"x")
            jobs, problems = ul.plan(str(lib))
            self.assertEqual([j[2] for j in jobs], ["mjunit_nbr_v1"])
            self.assertTrue(any("no units.json" in p for p in problems))
            (lib / "units.json").write_text('{"units": [{"unit": "nbr"}, {"unit": "lmbyte"}]}')
            jobs, problems = ul.plan(str(lib))
            self.assertTrue(any("libmojolearn_core.so: units not installed beside it: lmbyte" in p for p in problems))
            (lib / "libmojolearn_unit_lmbyte.so").write_bytes(b"x")
            (lib / "libmojolearn_core_sm_89_identical.so").write_bytes(b"x")
            jobs, problems = ul.plan(str(lib))
            self.assertTrue(any("libmojolearn_core_sm_89_identical.so: units not installed beside it: lmbyte, nbr" in p
                                for p in problems))
            self.assertEqual(len(jobs), 2)
            # --front: only the CPU front is checked (a machine without the GPU); a front not installed is refused
            jobs, problems = ul.plan(str(lib), {"mojolearn_core"})
            self.assertEqual((len(jobs), problems), (2, []))
            self.assertTrue(ul.plan(str(lib), {"mojolearn_core_gfx942_identical"})[1])


class FrameworkEnv(unittest.TestCase):
    """The adapters step's torch environment (moved with framework_env from tools/adapter_gate.py, lane w520-c1)."""

    def test_framework_env_puts_torch_lib_first_on_amd_only_and_never_changes_its_base(self):
        with tempfile.TemporaryDirectory() as td:
            venv = Path(td) / "venv"
            lib = venv / "lib" / "python3.12" / "site-packages" / "torch" / "lib"
            lib.mkdir(parents=True)
            base = {"LD_LIBRARY_PATH": "/job/lib", "KEEP": "1"}
            amd = smoke.framework_env("amd", venv, base)
            parts = amd["LD_LIBRARY_PATH"].split(":")
            self.assertEqual(parts[0], str(lib))
            self.assertTrue(parts[-1].startswith("/opt/rocm"))
            self.assertEqual(len(parts), 2)
            self.assertEqual(amd["KEEP"], "1")
            self.assertEqual(base, {"LD_LIBRARY_PATH": "/job/lib", "KEEP": "1"})
            self.assertEqual(smoke.framework_env("nvidia", venv, base), base)

    def test_the_torch_index_and_device_per_vendor_and_no_second_runner(self):
        self.assertEqual(smoke.adapter_index_args("torch", "cpu"), ["--extra-index-url", smoke.ADAPTER_TORCH_CPU_INDEX])
        self.assertEqual(smoke.adapter_index_args("torch", "amd")[:2], ["--index-url", smoke.TORCH_INDEX["amd"]])
        self.assertEqual(smoke.adapter_index_args("torch", "nvidia"), [])
        self.assertEqual(smoke.adapter_index_args("anndata", "amd"), [])
        self.assertEqual(smoke.TORCH_DEVICE["amd"], "cuda:0")
        for gone in ("adapter_gate.py", "adapter_wheel_smoke.py", "check_medimage_adapter.py"):
            self.assertFalse((ROOT / "tools" / gone).exists(), gone)


if __name__ == "__main__":
    unittest.main()
