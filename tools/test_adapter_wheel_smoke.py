# SPDX-License-Identifier: Apache-2.0
"""tools/adapter_wheel_smoke.py's verdicts, with a stand-in interpreter (no torch, max, GPU or wheel)."""
import importlib.util
import json
import os
import stat
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("adapter_wheel_smoke", Path(__file__).with_name("adapter_wheel_smoke.py"))
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)

ADAPTERS = dict(directory="/x/_adapters", vendor="hip", arch="gfx942",
                torch=dict(series="2.13", backend="rocm", index_url="https://download.pytorch.org/whl/rocm7.2"),
                max=dict(version="26.7.0"), requirements=dict(torch="torch>=2.13,<2.14", max="max==26.7.0"),
                paths=dict(native="/x/libmojolearn_adapter.so", torch="/x/mojolearn_torch.so", max="/x/mojolearn_ops.mojoc"))


def fake_python(tmp_path, facts):
    """An executable that answers the probe with `facts`, whatever it is asked."""
    path = tmp_path / "python"
    path.write_text("#!/bin/sh\ncat <<'EOF'\n" + json.dumps(facts) + "\nEOF\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def verdict(tmp_path, facts, *extra):
    out = tmp_path / "out"
    code = smoke.main(["--python", fake_python(tmp_path, facts), "--out", str(out), *extra])
    return code, json.loads((out / "adapter-smoke.json").read_text())


def test_no_framework_is_reported_not_passed(tmp_path):
    code, report = verdict(tmp_path, dict(adapters=ADAPTERS, torch_importable=False, max_importable=False))
    assert (code, report["status"]) == (0, "NO_FRAMEWORK")
    assert report["frameworks"] == dict(torch="absent", max="absent")


def test_a_wheel_without_adapters_fails(tmp_path):
    code, report = verdict(tmp_path, dict(adapters_error="ImportError: no adapters.json", torch_importable=True))
    assert (code, report["status"]) == (1, "FAILED")
    assert "carries no usable framework adapters" in report["problems"][0]


def test_require_turns_an_absent_framework_into_a_failure(tmp_path):
    code, report = verdict(tmp_path, dict(adapters=ADAPTERS, torch_importable=False, max_importable=False),
                           "--require", "torch")
    assert (code, report["status"]) == (1, "FAILED")


#: the [torch]/[max] extras as an installed wheel's metadata lists them (setuptools orders the specifiers)
EXTRAS = dict(torch=["torch<2.14,>=2.13", "onnx>=1.18", "onnxscript>=0.5"], max=["max==26.7.0"],
              numpy=["numpy>=1.26.4"])


def test_install_uses_the_index_the_registration_was_built_against():
    cmds = smoke.install_commands("py", ADAPTERS, ["torch", "max"], EXTRAS)
    assert cmds["install-torch"][-4:] == ["--index-url", "https://download.pytorch.org/whl/rocm7.2",
                                          "--extra-index-url", "https://pypi.org/simple"]
    assert "torch<2.14,>=2.13" in cmds["install-torch"]
    assert cmds["install-max"][-1] == "max==26.7.0"
    pypi = dict(ADAPTERS, torch=dict(ADAPTERS["torch"], index_url="https://pypi.org/simple"))
    assert "--index-url" not in smoke.install_commands("py", pypi, ["torch"], EXTRAS)["install-torch"]


def test_install_is_the_users_extra_with_onnx_and_test_dependencies():
    # 0.8.57 gate-apple: the venv got only the torch pin, so torch.onnx.export found no onnx
    cmd = smoke.install_commands("py", ADAPTERS, ["torch"], EXTRAS, test_deps={"torch": ("torchvision",)})["install-torch"]
    i = cmd.index("install") + 2
    assert cmd[i:i + 4] == ["torch<2.14,>=2.13", "onnx>=1.18", "onnxscript>=0.5", "torchvision"]
    assert "numpy>=1.26.4" not in cmd


def test_install_refuses_a_missing_or_disagreeing_extra():
    with pytest.raises(ValueError, match=r"declares no \[torch\] extra"):
        smoke.install_commands("py", ADAPTERS, ["torch"], dict(EXTRAS, torch=[]))
    with pytest.raises(ValueError, match="does not carry the adapters' pin"):
        smoke.install_commands("py", ADAPTERS, ["torch"], dict(EXTRAS, torch=["torch>=2.12", "onnx>=1.18"]))
    with pytest.raises(ValueError, match=r"declares no \[max\] extra"):
        smoke.install_commands("py", ADAPTERS, ["max"], None)


def test_a_wheel_without_the_extra_fails_the_install(tmp_path):
    code, report = verdict(tmp_path, dict(adapters=ADAPTERS, torch_importable=False, max_importable=False),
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
                                  "Provides-Extra: torch\nRequires-Dist: torch>=2.13,<2.14; extra == \"torch\"\n"
                                  "Requires-Dist: onnx>=1.18; extra == \"torch\"\n"
                                  "Provides-Extra: max\nRequires-Dist: max==26.7.0; extra == \"max\"\n"
                                  "Requires-Dist: mojolearn-nvidia==9.9.9\n\n")
    env = dict(os.environ, PYTHONPATH=str(tmp_path / "site"))
    facts = json.loads(subprocess.run([sys.executable, "-c", smoke.PROBE], env=env, capture_output=True,
                                      text=True, check=True).stdout.splitlines()[-1])
    assert facts["extras_distribution"] == "mojolearn-core", facts
    assert facts["extras"]["max"] == ["max==26.7.0"]
    assert facts["extras"]["torch"][1] == "onnx>=1.18"
    assert smoke._requirement_key(facts["extras"]["torch"][0]) == smoke._requirement_key("torch>=2.13,<2.14")


def test_the_loader_refusal_is_recognized(tmp_path):
    (tmp_path / "torch-compile").mkdir()
    (tmp_path / "torch-compile" / "adapter-results.json").write_text(json.dumps(dict(
        failures=["ImportError: mojolearn.adapters.torch cannot load: it was built for torch 2.13.x"])))
    assert smoke.refused(tmp_path)
    (tmp_path / "torch-compile" / "adapter-results.json").write_text(json.dumps(dict(failures=["AssertionError"])))
    assert not smoke.refused(tmp_path)


def test_the_phases_are_the_whole_model_ones(tmp_path):
    # the stand-in exits 0 for every phase: torch.compile, torch training, then MAX training
    code, report = verdict(tmp_path, dict(adapters=ADAPTERS, torch_importable=True, max_importable=True),
                           "--require", "torch,max")
    assert (code, report["status"]) == (0, "PASSED")
    assert set(report["phases"]) == {"torch-compile", "torch-training", "max-training"}
    assert report["frameworks"] == dict(torch="ran", max="ran")
    argv = json.loads((tmp_path / "out" / "torch-compile.log").read_text().splitlines()[0][len("argv: "):])
    assert argv[1].endswith("check_native_adapters.py") and "--installed" in argv


def test_no_per_operation_phase_or_checker_remains():
    text = Path(smoke.__file__).read_text()
    assert "check_max_native_adapters" not in text
    assert not (Path(smoke.__file__).parent / "check_max_native_adapters.py").exists()


def test_max_training_needs_torch_training(tmp_path):
    code, report = verdict(tmp_path, dict(adapters=ADAPTERS, torch_importable=False, max_importable=True),
                           "--require", "max")
    assert (code, report["status"]) == (1, "FAILED")
    assert "max-training" not in report["phases"]
    assert report["frameworks"]["max"].startswith("not run")


def test_install_phases_get_the_install_bound_and_the_others_the_phase_bound(tmp_path, monkeypatch):
    facts = dict(adapters=ADAPTERS, torch_importable=True, max_importable=True, extras=EXTRAS)
    monkeypatch.setattr(smoke, "probe", lambda python, out: facts)
    monkeypatch.setattr(smoke, "install_commands",
                        lambda python, adapters, wanted, extras, test_deps=None: {"install-" + w: ["true"] for w in wanted})
    bounds = {}

    def fake_run(name, argv, out, seconds, env=None):
        bounds[name] = seconds
        return dict(exit=0, seconds=0.0, log=name + ".log", timed_out=False)
    monkeypatch.setattr(smoke, "run", fake_run)
    assert smoke.main(["--python", "/py", "--out", str(tmp_path / "out"), "--install", "torch,max",
                       "--require", "torch,max"]) == 0
    assert bounds == {"install-torch": smoke.INSTALL_SECONDS, "install-max": smoke.INSTALL_SECONDS,
                      "torch-compile": smoke.PHASE_SECONDS, "torch-training": smoke.PHASE_SECONDS,
                      "max-training": smoke.PHASE_SECONDS}
    assert (smoke.INSTALL_SECONDS, smoke.PHASE_SECONDS) == (2400, 900)
    smoke.main(["--python", "/py", "--out", str(tmp_path / "o2"), "--install", "torch", "--seconds", "5",
                "--install-seconds", "7"])
    assert bounds["install-torch"] == 7 and bounds["torch-compile"] == 5


def test_the_anndata_front_end_runs_as_its_own_phase(tmp_path):
    # sc-anndata-1: the AnnData front-end is a phase of its own when anndata imports, recorded under `frontends`
    # so the frameworks' verdict (torch, max) is the same with or without it
    code, report = verdict(tmp_path, dict(adapters=ADAPTERS, torch_importable=False, max_importable=False,
                                          anndata_importable=True), "--require", "anndata")
    assert (code, report["status"]) == (0, "PASSED")
    assert report["frameworks"] == dict(torch="absent", max="absent")
    assert report["frontends"] == dict(anndata="ran", mudata="absent", medimage="absent")
    argv = json.loads((tmp_path / "out" / "anndata.log").read_text().splitlines()[0][len("argv: "):])
    assert argv[1].endswith("check_anndata_adapter.py")


def test_a_required_absent_anndata_fails(tmp_path):
    code, report = verdict(tmp_path, dict(adapters=ADAPTERS, torch_importable=False, max_importable=False),
                           "--require", "anndata")
    assert (code, report["status"]) == (1, "FAILED")
    assert report["frontends"] == dict(anndata="absent", mudata="absent", medimage="absent")
    assert "--require anndata: absent" in report["problems"]


def test_the_anndata_extra_installs_from_the_wheel_metadata():
    cmds = smoke.install_commands("py", ADAPTERS, ["anndata"], dict(anndata=["anndata>=0.10"]))
    assert cmds == {"install-anndata": ["py", "-m", "pip", "install", "--disable-pip-version-check", "anndata>=0.10"]}


def test_the_mudata_front_end_runs_as_its_own_phase(tmp_path):
    # mudata-1: the MuData front-end is a phase of its own when mudata imports (mudata brings anndata, so both run)
    code, report = verdict(tmp_path, dict(adapters=ADAPTERS, torch_importable=False, max_importable=False,
                                          anndata_importable=True, mudata_importable=True), "--require", "mudata")
    assert (code, report["status"]) == (0, "PASSED")
    assert report["frameworks"] == dict(torch="absent", max="absent")
    assert report["frontends"] == dict(anndata="ran", mudata="ran", medimage="absent")
    argv = json.loads((tmp_path / "out" / "mudata.log").read_text().splitlines()[0][len("argv: "):])
    assert argv[1].endswith("check_mudata_adapter.py")


def test_a_required_absent_mudata_fails(tmp_path):
    code, report = verdict(tmp_path, dict(adapters=ADAPTERS, torch_importable=False, max_importable=False,
                                          anndata_importable=True), "--require", "mudata")
    assert (code, report["status"]) == (1, "FAILED")
    assert report["frontends"] == dict(anndata="ran", mudata="absent", medimage="absent")
    assert "--require mudata: absent" in report["problems"]


def test_the_anndata_extra_installs_mudata_too():
    # one extra for both front-ends: --install anndata installs what the wheel's [anndata] extra lists
    cmds = smoke.install_commands("py", ADAPTERS, ["anndata"], dict(anndata=["anndata>=0.10", "mudata>=0.2"]))
    assert cmds == {"install-anndata": ["py", "-m", "pip", "install", "--disable-pip-version-check", "anndata>=0.10",
                                        "mudata>=0.2"]}


def test_mudata_is_not_an_install_word(tmp_path):
    with pytest.raises(SystemExit):
        smoke.main(["--python", "/py", "--out", str(tmp_path / "o"), "--install", "mudata"])


def test_the_medimage_front_end_runs_as_its_own_phase(tmp_path):
    # med-image-io-1: the medical image front-end is a phase of its own when nibabel and pydicom import, recorded
    # under `frontends` so the frameworks' verdict (torch, max) is the same with or without it
    code, report = verdict(tmp_path, dict(adapters=ADAPTERS, torch_importable=False, max_importable=False,
                                          medimage_importable=True), "--require", "medimage")
    assert (code, report["status"]) == (0, "PASSED")
    assert report["frameworks"] == dict(torch="absent", max="absent")
    assert report["frontends"] == dict(anndata="absent", mudata="absent", medimage="ran")
    argv = json.loads((tmp_path / "out" / "medimage.log").read_text().splitlines()[0][len("argv: "):])
    assert argv[1].endswith("check_medimage_adapter.py")


def test_a_required_absent_medimage_fails(tmp_path):
    code, report = verdict(tmp_path, dict(adapters=ADAPTERS, torch_importable=False, max_importable=False),
                           "--require", "medimage")
    assert (code, report["status"]) == (1, "FAILED")
    assert report["frontends"] == dict(anndata="absent", mudata="absent", medimage="absent")
    assert "--require medimage: absent" in report["problems"]


def test_the_medimage_extra_installs_from_the_wheel_metadata():
    cmds = smoke.install_commands("py", ADAPTERS, ["medimage"], dict(medimage=["nibabel>=5.3", "pydicom>=3.0"]))
    assert cmds == {"install-medimage": ["py", "-m", "pip", "install", "--disable-pip-version-check",
                                         "nibabel>=5.3", "pydicom>=3.0"]}
