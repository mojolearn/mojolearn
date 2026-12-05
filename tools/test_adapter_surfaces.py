# SPDX-License-Identifier: Apache-2.0
"""The framework adapters are whole-model only (Andrew, 2026-10-24): source and docs checks, no torch,
MAX, GPU or built binding needed. The per-operation surfaces (torch.ops.mojolearn.operation, MAX
mojolearn_matmul / mojolearn_relu / mojolearn_operation0..3, the native mojolearn_adapter_operation*
entries) were removed (docs/TOMBSTONES.md) and must not come back."""
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_the_per_operation_surfaces_are_gone_from_the_docs():
    # Andrew, 2026-10-24: whole-model only; the removed per-op names have nothing left to exclude
    rows = {line.split("\t", 1)[0] for line in
            (REPO / "docs-site/api_exclude.txt").read_text().splitlines() if "\t" in line and not line.startswith("#")}
    names = ["torch.ops.mojolearn.operation", "max.mojolearn_matmul", "max.mojolearn_relu"] + \
        [f"max.mojolearn_operation{i}" for i in range(4)]
    for name in names:
        assert name not in rows, name
    guide = (REPO / "docs-site/user_guide/framework_adapters.md").read_text()
    for name in ("mojolearn.operation", "mojolearn_matmul", "mojolearn_relu", "mojolearn_operation"):
        assert name not in guide, name
    for name in ("run_torch", "import_model"):
        assert name in guide, name
    for name in ("torch.ops.mojolearn.train", "mojolearn_train", "custom_extensions"):   # removed 2026-11-30
        assert name not in guide, name
    assert "In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs." in guide


def test_the_registered_framework_operators_stay_removed():
    # The per-operation surfaces were removed on 2026-10-24, torch.ops.mojolearn.train and the MAX operations
    # mojolearn_train / _resume on 2026-11-30 (docs/TOMBSTONES.md): their sources, build and package stay gone and
    # their modules refuse with the replacement.
    for path in ("adapters/torch", "adapters/max_ops", "adapters/native", "packaging/adapters",
                 "bindings/mojolearn/adapters/_shipped.py"):
        assert not (REPO / path).exists(), path
    for leaf, words in (("torch.py", ("Sequential", "run_torch")), ("max.py", ("Sequential", "Buffer.from_dlpack"))):
        text = (REPO / "bindings/mojolearn/adapters" / leaf).read_text()
        assert "raise ImportError(" in text and all(w in text for w in words), leaf
        assert "load_library" not in text and "custom_extensions()" not in text, leaf
    pyproject = (REPO / "bindings/pyproject.toml").read_text()
    assert "\nmax = [" not in pyproject and '"_adapters/*"' not in pyproject


def test_the_checkers_and_smoke_name_no_per_operation_tool():
    for path in ("tools/adapter_wheel_smoke.py", "tools/adapter_gate.py", "tools/release_wheel_smoke.sh",
                 "tools/check_native_adapters.py"):
        text = (REPO / path).read_text()
        for gone in ("check_max_native_adapters", "check_native_adapter_abi", "check_native_adapter_transport",
                     "check_max_adapter_fault", "adapter_payload", "ops.mojolearn.operation(",
                     "mojolearn_operation0", "mojolearn_matmul", "check_max_training_adapters",
                     "check_native_training_adapters"):
            assert gone not in text, (path, gone)


def test_the_transfer_probe_parses_without_torch():
    import subprocess
    import sys
    r = subprocess.run([sys.executable, str(REPO / "tools/adapter_transfer_probe.py"), "--help"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "call_ms" in r.stdout
    assert "program.run_torch(x)" in (REPO / "tools/adapter_transfer_probe.py").read_text()


def test_the_registered_torch_operator_stays_removed():
    # Andrew, 2026-11-30 (docs/TOMBSTONES.md "torch.ops.mojolearn.train"): no torch registration in the tree, the
    # build or the docs; mojolearn.adapters.torch refuses by name with the replacement; run_torch stays.
    assert not (REPO / "adapters/torch").exists()
    for path in REPO.joinpath("adapters").rglob("*"):
        if path.is_file() and path.suffix in (".cpp", ".h", ".mojo"):
            assert "TORCH_LIBRARY(" not in path.read_text(errors="replace"), path
    module = (REPO / "bindings/mojolearn/adapters/torch.py").read_text()
    assert "raise ImportError(" in module and "Sequential" in module and "run_torch" in module
    assert "load_library" not in module
    assert not (REPO / "packaging/adapters/fetch_torch.py").exists()
    guide = (REPO / "docs-site/user_guide/framework_adapters.md").read_text()
    assert "torch.ops.mojolearn.train" not in guide
