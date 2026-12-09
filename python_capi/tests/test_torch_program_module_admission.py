# SPDX-License-Identifier: Apache-2.0
"""ImportedProgram.run_torch at the PyTorch boundary: the import order of PyTorch and Mojolearn, and hook-free
admission of PyTorch's namespace (a replaced module, allocator or dtype is refused by TypeError without running a
hook of it; an ordinary module-level __getattr__ is never consulted).

Ported by lane parity-tests (2026-12-09) from the old package's
bindings/mojolearn/tests/test_torch_program_module_admission.py (last at e8b04101e1^); the old door's admission it
tests (bindings/autograd_torch_program_pyapi_door.mojo:150-275) is the runtime's `_torch_admitted` again
(python_capi/mojolearn_capi/_runtime.py). Every case runs a child interpreter on the INSTALLED package (no
PYTHONPATH, an empty working directory; _adapter_support.child), as the old file's did. Needs the `mojolearn[torch]`
extra (torch, onnx): `onnx` writes the one-node model here (test input), PyTorch's own `assert_close` compares at
rtol 0, atol 0. The MAX adapter had no counterpart in the old tree (its device route is test_device_arrays.py's)."""
import pytest

np = pytest.importorskip("numpy")
onnx = pytest.importorskip("onnx")
# every case runs a child that imports torch
pytest.importorskip("torch")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from _adapter_support import child  # noqa: E402


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    path = tmp_path_factory.mktemp("torch-program-module") / "add.onnx"
    graph = helper.make_graph(
        [helper.make_node("Add", ["x", "offset"], ["y"])], "add",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
        [numpy_helper.from_array(np.full((2, 3), 2, dtype=np.float32), "offset")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, path)
    return path


def run_case(artifact, imports, body, tmp_path):
    # the child imports what a user imports (no PYTHONPATH, an empty working directory: _adapter_support.child)
    code = imports + f"""
import pathlib, sys, types
assert pathlib.Path(mojolearn.__file__).resolve().is_relative_to(pathlib.Path(sys.prefix)), mojolearn.__file__
program = mojolearn.import_model({str(artifact)!r}, numeric_mode='identical')
x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
expected = x + 2
""" + body
    result = child(code, tmp_path, env={"MOJOLEARN_NUMERIC_MODE": "identical"})
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("imports", ["import torch\nimport mojolearn\n", "import mojolearn\nimport torch\n"])
def test_optional_framework_import_order(artifact, imports, tmp_path):
    run_case(artifact, imports, "torch.testing.assert_close(program.run_torch(x), expected, rtol=0, atol=0)\n",
             tmp_path)


def test_ordinary_module_hook_is_not_executed(artifact, tmp_path):
    run_case(artifact, "import torch\nimport mojolearn\n", """
calls = []
def hostile(name):
    calls.append(name)
    raise AssertionError('module hook executed')
previous = torch.__dict__.get('__getattr__')
torch.__dict__['__getattr__'] = hostile
try:
    result = program.run_torch(x)
finally:
    torch.__dict__['__getattr__'] = previous
assert calls == [], calls
torch.testing.assert_close(result, expected, rtol=0, atol=0)
""", tmp_path)


@pytest.mark.parametrize("replacement", ["module", "allocator", "dtype"])
def test_replaced_namespace_is_refused_without_hooks(artifact, replacement, tmp_path):
    body = """
calls = []
class HostileModule(types.ModuleType):
    def __getattribute__(self, name):
        calls.append(name)
        raise AssertionError('module subclass hook executed')
"""
    if replacement == "module":
        body += "owner, key, value = sys.modules, 'torch', HostileModule('torch')\n"
    elif replacement == "allocator":
        body += "owner, key, value = torch._C.__dict__, '_VariableFunctions', HostileModule('allocator')\n"
    else:
        body += "owner, key, value = torch.__dict__, 'float32', torch.float64\n"
    body += """
previous = owner[key]
owner[key] = value
try:
    try:
        program.run_torch(x)
    except TypeError:
        pass
    else:
        raise AssertionError('replaced native namespace accepted')
finally:
    owner[key] = previous
assert calls == [], calls
torch.testing.assert_close(program.run_torch(x), expected, rtol=0, atol=0)
"""
    run_case(artifact, "import torch\nimport mojolearn\n", body, tmp_path)
