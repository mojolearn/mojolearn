"""Installed metadata qualification remains independent of third-party packages."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("numpy_free_check", Path(__file__).with_name("check_numpy_free_runtime.py"))
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


@pytest.mark.parametrize("requires,extras", [
    ([], []),
    (['numpy>=1.26.4; extra == "numpy"'], ["numpy"]),
    # the adapter's extras (python_capi/pyproject.toml): numpy, and test = numpy + pytest + pytest-xdist
    (['numpy>=1.26.4; extra == "numpy"', 'numpy>=1.26.4; extra == "test"', 'pytest; extra == "test"',
      'pytest-xdist; extra == "test"'], ["numpy", "test"]),
    # the framework adapters' extras
    (['torch>=2.13,<2.14; extra == "torch"', 'max==26.5.0; extra == "max"'], ["torch", "max"]),
    # the AnnData front-end's extra
    (['anndata>=0.10; extra == "anndata"'], ["anndata"]),
    # the same extra also installs the MuData front-end's mudata
    (['anndata>=0.10; extra == "anndata"', 'mudata>=0.2; extra == "anndata"'], ["anndata"]),
])
def test_only_optional_extras_are_allowed(requires, extras):
    assert check.metadata_errors(requires, extras) == []


@pytest.mark.parametrize("requires,extras", [
    (["numpy>=1.26.4"], ["numpy"]),
    (['numpy>=1.26.4; extra == "numpy"'], []),
    (['numpy>=1.26.4; extra == "numpy" or python_version >= "3"'], ["numpy"]),
    (['numpy>=1.26.4; extra == "other"'], ["numpy"]),
    (["pytest"], ["test"]),
    (['pytest; extra == "numpy"'], ["numpy", "test"]),
    (['scipy; extra == "test"'], ["test"]),
    # the split vendor wheels' pins belong to the file-free / vendor projects, never the package's owner
    (["mojolearn-core==1.2.3"], []),
    (["torch>=2.13,<2.14"], ["torch"]),
    (['torch>=2.13,<2.14; extra == "max"'], ["torch", "max"]),
    (['torch>=2.13,<2.14; extra == "torch"'], []),
    (['maxwell==1; extra == "max"'], ["max"]),
    (["anndata>=0.10"], ["anndata"]),
    (['anndata>=0.10; extra == "torch"'], ["torch", "anndata"]),
    (['anndata>=0.10; extra == "anndata"'], []),
    (["mudata>=0.2"], ["anndata"]),
    (['mudata>=0.2; extra == "torch"'], ["torch", "anndata"]),
    (['mudata>=0.2; extra == "mudata"'], ["mudata"]),
])
def test_unconditional_numpy_other_packages_and_vendor_pins_fail(requires, extras):
    assert check.metadata_errors(requires, extras)


@pytest.mark.parametrize("dependency", ["onnx>=1.18", "onnxscript>=0.5"])
def test_onnx_packages_are_no_dependency_even_of_the_torch_extra(dependency):
    # lane onnx-port (2026-12-10): the core reads and writes .onnx itself and nothing in the package imports onnx or
    # onnxscript, so neither may come back as a requirement, in the torch extra or anywhere
    assert check.metadata_errors([dependency + '; extra == "torch"'], ["torch"])
    assert check.metadata_errors([dependency + "; extra == 'torch'"], ["torch"])
    for marker, extras in [
        ("", ["torch"]),
        ('; extra == "torch"', []),
        ('; extra == "max"', ["torch", "max"]),
        ('; extra == "test"', ["test"]),
        ('; extra == "torch" or python_version >= "3"', ["torch"]),
    ]:
        assert check.metadata_errors([dependency + marker], extras)
    assert check.metadata_errors(['onnxruntime; extra == "torch"'], ["torch"])
