# SPDX-License-Identifier: Apache-2.0
"""The framework adapters' packaging glue, on inert files (no compiler, no GPU, no torch, no network).

    .pixi/envs/test/bin/python -m pytest -q packaging/adapters/test_adapters.py

Covers packaging/adapters/{pins.json,manifest.py,build.sh}, the
pins against python/pyproject.toml's extras, the installed loader's constants
(python/mojolearn/adapters/_shipped.py), stage_libs.py's adapter RUNPATHs,
ptx_contract.py's IDENTICAL scope and the native-source inventory rule.
"""
import ast
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import posixpath
import subprocess
import sys
import tomllib
import zipfile

import pytest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


manifest = load("adapter_manifest_under_test", HERE / "manifest.py")
# Packaging checks consume source metadata, not the installed native bridge.
# Importing _shipped as an unrelated module breaks its relative package imports
# and would require compiled bindings in this intentionally inert test suite.
_SHIPPED_CONSTANTS = {"SCHEMA", "ABI", "DIRECTORY", "MANIFEST", "FILES"}
shipped = {
    node.targets[0].id: ast.literal_eval(node.value)
    for node in ast.parse((REPO / "python/mojolearn/adapters/_shipped.py").read_text()).body
    if isinstance(node, ast.Assign) and len(node.targets) == 1
    and isinstance(node.targets[0], ast.Name) and node.targets[0].id in _SHIPPED_CONSTANTS
}
stage_libs = load("stage_libs_adapters_under_test", REPO / "packaging/linux/stage_libs.py")
sys.path.insert(0, str(REPO / "packaging/linux"))
ptx_contract = load("ptx_contract_adapters_under_test", REPO / "packaging/linux/ptx_contract.py")
sys.path.insert(0, str(REPO / "tools"))
qualification = load("check_linux_release_qualification_adapters", REPO / "tools/check_linux_release_qualification.py")

PINS = json.loads((HERE / "pins.json").read_text())


# ---------------------------------------------------------------- the pins

def test_pyproject_extras_are_the_pins():
    extras = tomllib.loads((REPO / "python/pyproject.toml").read_text())["project"]["optional-dependencies"]
    # The torch extra serves run_torch: torch with no ABI pin (nothing links against it) plus torch.onnx's export
    # dependencies. The Torch pin went with torch.ops.mojolearn.train (docs/TOMBSTONES.md).
    assert extras["torch"] == ["torch>=2.13", "onnx>=1.18", "onnxscript>=0.5"]
    assert "torch" not in PINS
    assert extras["max"] == [PINS["max"]["requirement"]]
    assert PINS["max"]["requirement"] == "max==" + PINS["max"]["version"]


def test_the_package_lists_the_adapters_and_ships_their_files_on_macos():
    config = tomllib.loads((REPO / "python/pyproject.toml").read_text())["tool"]["setuptools"]
    assert "mojolearn.adapters" in config["packages"]
    assert "_adapters/*" in config["package-data"]["mojolearn"]


def test_the_loader_and_the_builder_name_the_same_files():
    for name in ("SCHEMA", "ABI", "DIRECTORY", "MANIFEST", "FILES"):
        assert shipped[name] == getattr(manifest, name), name
    assert stage_libs.ADAPTER_DIR == manifest.DIRECTORY
    assert stage_libs.ADAPTER_NATIVE == manifest.FILES["native"]
    assert "torch" not in manifest.FILES and not hasattr(stage_libs, "ADAPTER_TORCH")



# ---------------------------------------------------------------- the manifest

def make_build(tmp, vendor="cuda", arch="sm_89", platform="linux", command_extra=()):
    out, logs, prefix = tmp / "out", tmp / "logs", tmp / "env"
    out.mkdir()
    logs.mkdir()
    (prefix / "conda-meta").mkdir(parents=True)
    for name, data in (("libmojolearn_adapter.so", b"native"), ("mojolearn_ops.mojoc", b"mojoc")):
        (out / name).write_bytes(data)
    for role in manifest.FILES:
        (logs / f"{role}-command.json").write_text(json.dumps(["tool", role, *command_extra]))
    (prefix / "conda-meta" / f"max-{PINS['max']['version']}-3.14release.json").write_text(
        json.dumps(dict(name="max", version=PINS["max"]["version"])))
    (prefix / "conda-meta" / "mojo-1.0.0-release.json").write_text(json.dumps(dict(name="mojo", version="1.0.0")))
    return out, logs, prefix


def record(tmp, out, logs, prefix, vendor="cuda", arch="sm_89", platform="linux"):
    return manifest.record(out, vendor, arch, platform, logs, prefix, "Mojo 1.0.0", "a" * 40)


def test_record_finalize_check_round_trip(tmp_path):
    out, logs, prefix = make_build(tmp_path)
    doc = record(tmp_path, out, logs, prefix)
    assert doc["unstaged"]["native"]["sha256"] == hashlib.sha256(b"native").hexdigest()
    assert doc["requirements"] == dict(max=PINS["max"]["requirement"]) and "torch" not in doc
    assert "adapters/native/c_api.mojo" in doc["sources"] and "packaging/adapters/pins.json" in doc["sources"]
    (out / "libmojolearn_adapter.so").write_bytes(b"native, staged")   # stage_libs rewrote the RUNPATH
    final = manifest.finalize(out)
    assert not (out / manifest.BUILD_RECORD).exists()
    assert final["files"]["native"]["sha256"] == hashlib.sha256(b"native, staged").hexdigest()
    assert sorted(p.name for p in out.iterdir()) == sorted([*manifest.FILES.values(), manifest.MANIFEST])
    manifest.check(out, vendor="cuda", arch="sm_89")


def test_check_refuses_changed_extra_missing_and_mislabeled(tmp_path):
    out, logs, prefix = make_build(tmp_path)
    record(tmp_path, out, logs, prefix)
    manifest.finalize(out)
    with pytest.raises(manifest.ManifestError, match="architecture"):
        manifest.check(out, vendor="cuda", arch="sm_90a")
    with pytest.raises(manifest.ManifestError, match="vendor"):
        manifest.check(out, vendor="hip")
    (out / "stray.so").write_bytes(b"x")
    with pytest.raises(manifest.ManifestError, match="exactly"):
        manifest.check(out)
    (out / "stray.so").unlink()
    (out / "mojolearn_ops.mojoc").write_bytes(b"mojoc, edited after the manifest")
    with pytest.raises(manifest.ManifestError, match="differ"):
        manifest.check(out)
    (out / "mojolearn_ops.mojoc").unlink()
    with pytest.raises(manifest.ManifestError):
        manifest.check(out)


def test_record_refuses_the_test_only_route_and_unpinned_frameworks(tmp_path):
    out, logs, prefix = make_build(tmp_path, command_extra=("-DMOJOLEARN_ADAPTER_TEST_HOST_STAGING=1",))
    with pytest.raises(manifest.ManifestError, match="qualification-only"):
        record(tmp_path, out, logs, prefix)
    for path in (prefix / "conda-meta").glob("max-*.json"):
        path.write_text(json.dumps(dict(name="max", version="26.4.0")))
    (logs / "native-command.json").write_text(json.dumps(["mojo"]))
    (logs / "max-command.json").write_text(json.dumps(["mojo"]))
    with pytest.raises(manifest.ManifestError, match="max 26.4.0"):
        record(tmp_path, out, logs, prefix)


def test_record_refuses_a_vendor_arch_platform_that_is_no_set(tmp_path):
    out, logs, prefix = make_build(tmp_path)
    for vendor, arch, platform in (("cuda", "gfx942", "linux"), ("metal", "sm_89", "macos"), ("cuda", "sm_89", "macos"),
                                   ("hip", "apple", "linux")):
        with pytest.raises(manifest.ManifestError):
            manifest.record(out, vendor, arch, platform, logs, prefix, "m", "a" * 40)


def test_refresh_follows_rewritten_bytes(tmp_path):
    out, logs, prefix = make_build(tmp_path, vendor="metal", arch="apple", platform="macos")
    record(tmp_path, out, logs, prefix, vendor="metal", arch="apple", platform="macos")
    manifest.finalize(out)
    data = {p.name: p.read_bytes() for p in out.iterdir()}
    data["libmojolearn_adapter.so"] = b"stripped and re-signed"
    new = manifest.refresh(data[manifest.MANIFEST], lambda n: data[n], "shrink_wheel.py")
    digests = {n: (hashlib.sha256(d).hexdigest(), len(d)) for n, d in data.items() if n != manifest.MANIFEST}
    doc = manifest.validate(json.loads(new), digests, vendor="metal", arch="apple")
    assert doc["post_build"] == ["shrink_wheel.py"]


# ---------------------------------------------------------------- build.sh, staging, scope

def test_build_script_parses_and_refuses_before_building(tmp_path):
    script = HERE / "build.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    env = dict(os.environ, MOJOLEARN_ADAPTER_TEST_HOST_STAGING="1")
    r = subprocess.run(["bash", str(script), str(tmp_path / "o"), str(tmp_path / "l"), "cuda", "sm_89"],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 2 and "test-only" in r.stderr
    r = subprocess.run(["bash", str(script), str(tmp_path / "o"), str(tmp_path / "l"), "rocm", "gfx942"],
                       capture_output=True, text=True)
    assert r.returncode == 2 and not (tmp_path / "o").exists()


def test_adapter_runpaths_reach_the_staged_runtime():
    origin = "site-packages/mojolearn/cuda_native/sm_89/_adapters"
    native = stage_libs.ADAPTER_RUNPATHS[stage_libs.ADAPTER_NATIVE].split(":")
    # the shared runtime at mojolearn/.libs, as the identical tier finds it
    assert posixpath.normpath(posixpath.join(origin, "../../../.libs")) == "site-packages/mojolearn/.libs"
    assert "$ORIGIN/../../../.libs" in native


def test_the_identical_passes_cover_the_cuda_adapter_library_only():
    assert ptx_contract.is_identical_cuda("mojolearn/cuda_native/sm_89/_adapters/libmojolearn_adapter.so")
    assert ptx_contract.is_identical_cuda("mojolearn/cuda/sm_89/_adapters/libmojolearn_adapter.so")
    assert not ptx_contract.is_identical_cuda("mojolearn/cuda_native/sm_89/_adapters/mojolearn_ops.mojoc")
    assert not ptx_contract.is_identical_cuda("mojolearn/hip_native/gfx942/_adapters/libmojolearn_adapter.so")


def test_adapter_sources_are_native_build_inputs_in_both_inventories():
    for rel in ("packaging/adapters/build.sh", "packaging/adapters/manifest.py", "packaging/adapters/pins.json",
                "adapters/native/abi.h", "adapters/native/c_api.mojo", "python/mojolearn/adapters/max.py"):
        assert qualification.is_native_source(rel), rel
    assert not qualification.is_native_source("packaging/adapters/test_adapters.py")
    shell = (REPO / "tools/linux_surface_qualification.sh").read_text()
    for needle in ("rel.startswith('packaging/adapters/') and not rel.startswith('packaging/adapters/test_')",
                   "'bindings/merged_groups.json', 'tools/merged_bindings.py'",
                   "'adapters/native/abi.h')):"):
        assert needle in shell


def test_the_adapter_modules_pass_the_wheel_python_audit():
    """Each imports only its own framework, lazily, and no platform math (portable_math/wheel.py)."""
    sys.path.insert(0, str(REPO / "packaging/portable_math"))
    wheel = load("portable_math_wheel_adapters", REPO / "packaging/portable_math/wheel.py")
    for leaf in ("__init__.py", "_shipped.py", "torch.py", "_torch_compile.py", "max.py", "mudata.py", "medimage.py"):
        path = REPO / "python/mojolearn/adapters" / leaf
        rel = "mojolearn/adapters/" + leaf
        assert wheel.dependency_errors(path, rel) == [], rel
        assert wheel.python_math_errors(path, rel) == [], rel
        assert wheel.numpy_errors(path, rel) == [], rel
    # the allowance is per file: torch in max.py is still refused
    assert wheel.ADAPTER_LAZY_IMPORTS["mojolearn/adapters/max.py"] == {"max"}
