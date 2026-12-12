# SPDX-License-Identifier: Apache-2.0
"""tools/adapter_wheel_smoke.py's verdicts, with a stand-in interpreter (no torch, GPU or wheel)."""
import importlib.util
import json
import os
import stat
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("adapter_wheel_smoke", Path(__file__).with_name("adapter_wheel_smoke.py"))
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)

ROCM = "https://download.pytorch.org/whl/rocm7.2"


def fake_python(tmp_path, facts):
    """An executable that answers the probe with `facts`, whatever it is asked."""
    path = tmp_path / "bindings"
    path.write_text("#!/bin/sh\ncat <<'EOF'\n" + json.dumps(facts) + "\nEOF\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def verdict(tmp_path, facts, *extra):
    out = tmp_path / "out"
    code = smoke.main(["--python", fake_python(tmp_path, facts), "--out", str(out), *extra])
    return code, json.loads((out / "adapter-smoke.json").read_text())


def test_no_framework_is_reported_not_passed(tmp_path):
    code, report = verdict(tmp_path, dict(torch_importable=False))
    assert (code, report["status"]) == (0, "NO_FRAMEWORK")
    assert report["frameworks"] == dict(torch="absent")


def test_a_wheel_that_cannot_be_probed_fails(tmp_path):
    # no shipped adapter file is needed any more (the MAX operations were removed, 2026-11-30): a wheel without
    # _adapters/ runs; an interpreter that cannot answer the probe fails
    code, report = verdict(tmp_path, dict(probe_error=["Traceback", "ImportError: mojolearn"], torch_importable=True))
    assert (code, report["status"]) == (1, "FAILED")
    assert "could not be probed" in report["problems"][0]


def test_require_turns_an_absent_framework_into_a_failure(tmp_path):
    code, report = verdict(tmp_path, dict(torch_importable=False),
                           "--require", "torch")
    assert (code, report["status"]) == (1, "FAILED")


#: the [torch] extra as an installed wheel's metadata lists it
EXTRAS = dict(torch=["torch>=2.13"],
              numpy=["numpy>=1.26.4"])


def test_install_uses_the_torch_index_it_is_given():
    cmds = smoke.install_commands("py", ["torch"], EXTRAS, torch_index=ROCM)
    # torch itself from the backend's index ONLY, first; then the whole extra from PyPI, which keeps that torch
    assert list(cmds) == ["install-torch-backend", "install-torch"]
    assert cmds["install-torch-backend"][-3:] == ["torch>=2.13", "--index-url", ROCM]
    assert "pypi.org" not in " ".join(cmds["install-torch-backend"]) and "--index-url" not in cmds["install-torch"]
    assert "torch>=2.13" in cmds["install-torch"]
    assert "--index-url" not in smoke.install_commands("py", ["torch"], EXTRAS)["install-torch"]
    pypi = smoke.install_commands("py", ["torch"], EXTRAS, torch_index="https://pypi.org/simple")
    assert "--index-url" not in pypi["install-torch"]


def test_install_is_the_users_extra_with_onnx_and_test_dependencies():
    # 0.8.57 gate-apple: the venv got only the torch pin, so torch.onnx.export found no onnx. Lane onnx-port: the extra
    # is torch alone; the exporter's packages come in as test packages (TORCH_EXPORT_TOOLS), in the same resolve
    cmd = smoke.install_commands("py", ["torch"], EXTRAS, test_deps={"torch": ("torchvision",)})["install-torch"]
    i = cmd.index("install") + 2
    assert cmd[i:i + 4] == ["torch>=2.13", "onnx>=1.18", "onnxscript>=0.5", "torchvision"]
    assert "numpy>=1.26.4" not in cmd


def test_install_refuses_a_missing_or_disagreeing_extra():
    with pytest.raises(ValueError, match=r"declares no \[torch\] extra"):
        smoke.install_commands("py", ["torch"], dict(EXTRAS, torch=[]))
    with pytest.raises(ValueError, match=r"declares no \[anndata\] extra"):
        smoke.install_commands("py", ["anndata"], None)
    # medimage is no extra since 2026-12-09 (the core reads NIfTI and DICOM): its checker's oracles come in as test
    # packages whatever the wheel declares, so a wheel without a [medimage] extra still installs them
    cmds = smoke.install_commands("py", ["medimage"], None)
    assert cmds["install-medimage"][-len(smoke.MEDIMAGE_ORACLES):] == smoke.MEDIMAGE_ORACLES


def test_a_wheel_without_the_extra_fails_the_install(tmp_path):
    code, report = verdict(tmp_path, dict(torch_importable=False),
                           "--install", "torch")
    assert (code, report["status"]) == (1, "FAILED")
    assert "declares no [torch] extra" in report["problems"][0]


def test_the_probe_reads_the_installed_extras(tmp_path):
    # the probe itself, in this interpreter: extras come from mojolearn-core on Linux, mojolearn on macOS
    import subprocess
    import sys
    pkg = tmp_path / "site" / "mojolearn_core-9.9.9.dist-info"
    pkg.mkdir(parents=True)
    (pkg / "METADATA").write_text("Metadata-Version: 2.4\nName: mojolearn-core\nVersion: 9.9.9\n"
                                  "Provides-Extra: torch\nRequires-Dist: torch>=2.13; extra == \"torch\"\n"
                                  "Requires-Dist: onnx>=1.18; extra == \"torch\"\n"
                                  "Provides-Extra: max\nRequires-Dist: max==26.7.0; extra == \"max\"\n"
                                  "Requires-Dist: mojolearn-nvidia==9.9.9\n\n")
    env = dict(os.environ, PYTHONPATH=str(tmp_path / "site"))
    facts = json.loads(subprocess.run([sys.executable, "-c", smoke.PROBE], env=env, capture_output=True,
                                      text=True, check=True).stdout.splitlines()[-1])
    assert facts["extras_distribution"] == "mojolearn-core", facts
    assert facts["extras"]["torch"][1] == "onnx>=1.18"
    assert smoke._requirement_key(facts["extras"]["torch"][0]) == smoke._requirement_key("torch>=2.13")


def test_the_phases_are_the_whole_model_ones(tmp_path):
    # the stand-in exits 0 for every phase: run_torch only (torch-training and max-training went with
    # torch.ops.mojolearn.train and the MAX operations, 2026-11-30)
    code, report = verdict(tmp_path, dict(torch_importable=True), "--require", "torch")
    assert (code, report["status"]) == (0, "PASSED")
    assert set(report["phases"]) == {"run-torch"}
    assert report["frameworks"] == dict(torch="ran")
    argv = json.loads((tmp_path / "out" / "run-torch.log").read_text().splitlines()[0][len("argv: "):])
    assert argv[1].endswith("check_native_adapters.py") and "--extension" not in argv


def test_no_per_operation_phase_or_checker_remains():
    text = Path(smoke.__file__).read_text()
    assert "check_max_native_adapters" not in text and "check_native_training_adapters" not in text
    assert not (Path(smoke.__file__).parent / "check_native_training_adapters.py").exists()
    assert not (Path(smoke.__file__).parent / "check_max_native_adapters.py").exists()
    assert "check_max_training_adapters" not in text and "_shipped" not in text
    assert not (Path(smoke.__file__).parent / "check_max_training_adapters.py").exists()


def test_the_max_converter_runs_as_its_own_phase(tmp_path):
    # max-converter-1: the MAX format converter (mojolearn.adapters.max) is a front-end phase when max imports
    code, report = verdict(tmp_path, dict(torch_importable=False, max_importable=True))
    assert (code, report["status"]) == (0, "PASSED")
    assert report["frontends"] == dict(anndata="absent", mudata="absent", medimage="absent", max="ran")
    assert report["skipped"] == {}
    argv = json.loads((tmp_path / "out" / "max.log").read_text().splitlines()[0][len("argv: "):])
    assert argv[1].endswith("check_max_adapter.py")


def test_an_absent_max_is_skipped_by_name_and_never_required(tmp_path):
    # MAX is optional (orchestrator, 2026-11-30): an absent MAX is SKIPPED by name, never a failure
    code, report = verdict(tmp_path, dict(torch_importable=False, medimage_importable=True), "--require", "medimage")
    assert (code, report["status"]) == (0, "PASSED")
    assert report["frontends"]["max"] == "absent" and report["skipped"]["max"].startswith("SKIPPED: MAX is not")
    with pytest.raises(SystemExit):   # max is not a --require word
        smoke.main(["--python", "/py", "--out", str(tmp_path / "o"), "--require", "max"])


def test_max_is_never_installed(tmp_path):
    # MAX is optional (orchestrator, 2026-11-30): no install word, no install command
    with pytest.raises(SystemExit):
        smoke.main(["--python", "/py", "--out", str(tmp_path / "o"), "--install", "max"])
    assert smoke.install_commands("py", ["max"], None) == {}
    assert not hasattr(smoke, "max_requirement")


def test_install_phases_get_the_install_bound_and_the_others_the_phase_bound(tmp_path, monkeypatch):
    facts = dict(torch_importable=True, extras=EXTRAS)
    monkeypatch.setattr(smoke, "probe", lambda python, out: facts)
    monkeypatch.setattr(smoke, "install_commands",
                        lambda python, wanted, extras, test_deps=None, torch_index=None: {"install-" + w: ["true"] for w in wanted})
    bounds = {}

    def fake_run(name, argv, out, seconds, env=None):
        bounds[name] = seconds
        return dict(exit=0, seconds=0.0, log=name + ".log", timed_out=False)
    monkeypatch.setattr(smoke, "run", fake_run)
    assert smoke.main(["--python", "/py", "--out", str(tmp_path / "out"), "--install", "torch",
                       "--require", "torch"]) == 0
    assert bounds == {"install-torch": smoke.INSTALL_SECONDS, "run-torch": smoke.PHASE_SECONDS}
    assert (smoke.INSTALL_SECONDS, smoke.PHASE_SECONDS) == (2400, 900)
    smoke.main(["--python", "/py", "--out", str(tmp_path / "o2"), "--install", "torch", "--seconds", "5",
                "--install-seconds", "7"])
    assert bounds["install-torch"] == 7 and bounds["run-torch"] == 5


def test_the_anndata_front_end_runs_as_its_own_phase(tmp_path):
    # sc-anndata-1: the AnnData front-end is a phase of its own when anndata imports, recorded under `frontends`
    # so the frameworks' verdict (torch) is the same with or without it
    code, report = verdict(tmp_path, dict(torch_importable=False,
                                          anndata_importable=True), "--require", "anndata")
    assert (code, report["status"]) == (0, "PASSED")
    assert report["frameworks"] == dict(torch="absent")
    assert report["frontends"] == dict(anndata="ran", mudata="absent", medimage="absent", max="absent")
    argv = json.loads((tmp_path / "out" / "anndata.log").read_text().splitlines()[0][len("argv: "):])
    assert argv[1].endswith("check_anndata_adapter.py")


def test_a_required_absent_anndata_fails(tmp_path):
    code, report = verdict(tmp_path, dict(torch_importable=False),
                           "--require", "anndata")
    assert (code, report["status"]) == (1, "FAILED")
    assert report["frontends"] == dict(anndata="absent", mudata="absent", medimage="absent", max="absent")
    assert "--require anndata: absent" in report["problems"]


def test_the_anndata_extra_installs_from_the_wheel_metadata():
    cmds = smoke.install_commands("py", ["anndata"], dict(anndata=["anndata>=0.10"]))
    assert cmds == {"install-anndata": ["py", "-m", "pip", "install", "--disable-pip-version-check", "anndata>=0.10"]}


def test_the_mudata_front_end_runs_as_its_own_phase(tmp_path):
    # mudata-1: the MuData front-end is a phase of its own when mudata imports (mudata brings anndata, so both run)
    code, report = verdict(tmp_path, dict(torch_importable=False,
                                          anndata_importable=True, mudata_importable=True), "--require", "mudata")
    assert (code, report["status"]) == (0, "PASSED")
    assert report["frameworks"] == dict(torch="absent")
    assert report["frontends"] == dict(anndata="ran", mudata="ran", medimage="absent", max="absent")
    argv = json.loads((tmp_path / "out" / "mudata.log").read_text().splitlines()[0][len("argv: "):])
    assert argv[1].endswith("check_mudata_adapter.py")


def test_a_required_absent_mudata_fails(tmp_path):
    code, report = verdict(tmp_path, dict(torch_importable=False,
                                          anndata_importable=True), "--require", "mudata")
    assert (code, report["status"]) == (1, "FAILED")
    assert report["frontends"] == dict(anndata="ran", mudata="absent", medimage="absent", max="absent")
    assert "--require mudata: absent" in report["problems"]


def test_the_anndata_extra_installs_mudata_too():
    # one extra for both front-ends: --install anndata installs what the wheel's [anndata] extra lists
    cmds = smoke.install_commands("py", ["anndata"], dict(anndata=["anndata>=0.10", "mudata>=0.2"]))
    assert cmds == {"install-anndata": ["py", "-m", "pip", "install", "--disable-pip-version-check", "anndata>=0.10",
                                        "mudata>=0.2"]}


def test_mudata_is_not_an_install_word(tmp_path):
    with pytest.raises(SystemExit):
        smoke.main(["--python", "/py", "--out", str(tmp_path / "o"), "--install", "mudata"])


def test_the_medimage_front_end_runs_as_its_own_phase(tmp_path):
    # med-image-io-1: the medical image front-end is a phase of its own when nibabel and pydicom import, recorded
    # under `frontends` so the frameworks' verdict (torch) is the same with or without it
    code, report = verdict(tmp_path, dict(torch_importable=False,
                                          medimage_importable=True), "--require", "medimage")
    assert (code, report["status"]) == (0, "PASSED")
    assert report["frameworks"] == dict(torch="absent")
    assert report["frontends"] == dict(anndata="absent", mudata="absent", medimage="ran", max="absent")
    argv = json.loads((tmp_path / "out" / "medimage.log").read_text().splitlines()[0][len("argv: "):])
    assert argv[1].endswith("check_medimage_adapter.py")


def test_a_required_absent_medimage_fails(tmp_path):
    code, report = verdict(tmp_path, dict(torch_importable=False),
                           "--require", "medimage")
    assert (code, report["status"]) == (1, "FAILED")
    assert report["frontends"] == dict(anndata="absent", mudata="absent", medimage="absent", max="absent")
    assert "--require medimage: absent" in report["problems"]


def test_the_medimage_extra_installs_from_the_wheel_metadata():
    cmds = smoke.install_commands("py", ["medimage"], dict(medimage=["nibabel>=5.3", "pydicom>=3.0"]))
    assert cmds == {"install-medimage": ["py", "-m", "pip", "install", "--disable-pip-version-check",
                                         "nibabel>=5.3", "pydicom>=3.0"]}


def test_medimage_needs_no_extra_its_checker_oracles_are_test_packages():
    # lane lost-mechanisms (2026-12-09): the shipped package declares no [medimage] extra (the core reads NIfTI and
    # DICOM itself); the checker's nibabel and pydicom are installed as test packages
    cmds = smoke.install_commands("py", ["medimage"], dict(torch=["torch>=2.13"]))
    assert cmds == {"install-medimage": ["py", "-m", "pip", "install", "--disable-pip-version-check",
                                         "nibabel>=5.3", "pydicom>=3.0"]}
