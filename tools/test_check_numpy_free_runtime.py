"""Installed metadata qualification remains independent of third-party packages."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("numpy_free_check", Path(__file__).with_name("check_numpy_free_runtime.py"))
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


@pytest.mark.parametrize("requires,extras,plugins", [
    ([], [], []),
    (['numpy>=1.26.4; extra == "verify"'], ["verify"], []),
    (['numpy>=1.26.4; extra == "numpy"'], ["numpy"], []),
    (['numpy>=1.26.4; extra == "numpy"', 'numpy>=1.26.4; extra == "verify"'], ["numpy", "verify"], []),
    (["mojolearn-amd==1.2.3", "mojolearn-nvidia==1.2.3", "numpy>=1.26.4; extra == 'verify'"],
     ["verify"], ["mojolearn-amd==1.2.3", "mojolearn-nvidia==1.2.3"]),
    # the framework adapters' extras (packaging/adapters/pins.json)
    (['torch>=2.13,<2.14; extra == "torch"', 'max==26.5.0; extra == "max"'], ["torch", "max"], []),
    # the AnnData front-end's extra (bindings/pyproject.toml)
    (['anndata>=0.10; extra == "anndata"'], ["anndata"], []),
    # the same extra also installs the MuData front-end's mudata
    (['anndata>=0.10; extra == "anndata"', 'mudata>=0.2; extra == "anndata"'], ["anndata"], []),
])
def test_only_optional_verifier_and_exact_split_plugins_are_allowed(requires, extras, plugins):
    assert check.metadata_errors(requires, extras, plugins) == []


@pytest.mark.parametrize("requires,extras,plugins", [
    (["numpy>=1.26.4"], ["verify"], []),
    (['numpy>=1.26.4; extra == "verify"'], [], []),
    (['numpy>=1.26.4; extra == "numpy"'], ["verify"], []),
    (['numpy>=1.26.4; extra == "numpy" or python_version >= "3"'], ["numpy"], []),
    (['numpy>=1.26.4; extra == "verify" or python_version >= "3"'], ["verify"], []),
    (['scipy; extra == "verify"'], ["verify"], []),
    (['numpy>=1.26.4; extra == "other"'], ["verify"], []),
    (["mojolearn-amd==1.2.3"], [], []),
    (["mojolearn-amd>=1.2.3"], [], ["mojolearn-amd==1.2.3"]),
    (["mojolearn-amd==1.2.2"], [], ["mojolearn-amd==1.2.3"]),
    (["mojolearn-amd==1.2.3; extra == 'amd'"], [], ["mojolearn-amd==1.2.3"]),
    (["mojolearn-amd==1.2.3", "mojolearn-amd==1.2.3"], [], ["mojolearn-amd==1.2.3"]),
    ([], [], ["mojolearn-amd==1.2.3"]),
    (["torch>=2.13,<2.14"], ["torch"], []),
    (['torch>=2.13,<2.14; extra == "max"'], ["torch", "max"], []),
    (['torch>=2.13,<2.14; extra == "torch"'], [], []),
    (['maxwell==1; extra == "max"'], ["max"], []),
    (["anndata>=0.10"], ["anndata"], []),
    (['anndata>=0.10; extra == "torch"'], ["torch", "anndata"], []),
    (['anndata>=0.10; extra == "anndata"'], [], []),
    (["mudata>=0.2"], ["anndata"], []),
    (['mudata>=0.2; extra == "torch"'], ["torch", "anndata"], []),
    (['mudata>=0.2; extra == "mudata"'], ["mudata"], []),
])
def test_unconditional_numpy_other_packages_and_invalid_plugin_pins_fail(requires, extras, plugins):
    assert check.metadata_errors(requires, extras, plugins)


@pytest.mark.parametrize("dependency", ["onnx>=1.18", "onnxscript>=0.5"])
def test_model_import_dependencies_require_only_declared_torch_extra(dependency):
    assert check.metadata_errors([dependency + '; extra == "torch"'], ["torch"], []) == []
    assert check.metadata_errors([dependency + "; extra == 'torch'"], ["torch"], []) == []
    for marker, extras in [
        ("", ["torch"]),
        ('; extra == "torch"', []),
        ('; extra == "max"', ["torch", "max"]),
        ('; extra == "verify"', ["verify"]),
        ('; extra == "torch" or python_version >= "3"', ["torch"]),
    ]:
        assert check.metadata_errors([dependency + marker], extras, [])
    assert check.metadata_errors(['onnxruntime; extra == "torch"'], ["torch"], [])
