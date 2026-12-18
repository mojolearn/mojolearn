# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ImportedProgram.run_torch at the PyTorch boundary: the import order of PyTorch and Mojolearn, and hook-free
admission of PyTorch's namespace (a replaced module, allocator or dtype is refused by TypeError without running a
hook of it; an ordinary module-level __getattr__ is never consulted).

Ported by lane parity-tests (2026-12-09) from the old package's
bindings/mojolearn/tests/test_torch_program_module_admission.py (last at e8b04101e1^); the old door's admission it
tests (bindings/autograd_torch_program_pyapi_door.mojo:150-275) is the runtime's `_torch_admitted` again
(python_capi/mojolearn_capi/_runtime.py). Every case runs a child interpreter on the INSTALLED package (no
PYTHONPATH, an empty working directory; _adapter_support.child), as the old file's did. Needs the `mojolearn[torch]`
extra (torch). The one-node model (test input) is written here as protobuf bytes (`_onnx_add_model`, onnx.proto's field
numbers: the model onnx.helper wrote before lane onnx-port, 2026-12-10, so the test no longer needs the onnx package,
which left the extra); PyTorch's own `assert_close` compares at rtol 0, atol 0. The MAX adapter had no counterpart in
the old tree (its device route is the DLPack forms tests of python_capi/tests/test_stub_forms.py)."""
import struct

import pytest

np = pytest.importorskip("numpy")
# every case runs a child that imports torch
pytest.importorskip("torch")

from _adapter_support import child  # noqa: E402


def _varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _len_field(num, payload):
    """A length-delimited field (a string, bytes or an embedded message)."""
    return _varint(num << 3 | 2) + _varint(len(payload)) + payload


def _int_field(num, value):
    return _varint(num << 3) + _varint(value)


def _value_info(name, dims):
    """ValueInfoProto: name (1), type (2) = tensor_type (1) {elem_type (1) FLOAT, shape (2) {dim (1) {dim_value}}}."""
    shape = b"".join(_len_field(1, _int_field(1, d)) for d in dims)
    tensor = _int_field(1, 1) + _len_field(2, shape)
    return _len_field(1, name.encode()) + _len_field(2, _len_field(1, tensor))


def _onnx_add_model():
    """y = x + offset (x float32 [2, 3], offset the float32 [2, 3] initializer of 2.0): ir_version 10, opset 17."""
    offset = (_int_field(1, 2) + _int_field(1, 3) + _int_field(2, 1) + _len_field(8, b"offset")
              + _len_field(9, struct.pack("<6f", *([2.0] * 6))))
    node = _len_field(1, b"x") + _len_field(1, b"offset") + _len_field(2, b"y") + _len_field(4, b"Add")
    graph = (_len_field(1, node) + _len_field(2, b"add") + _len_field(5, offset)
             + _len_field(11, _value_info("x", [2, 3])) + _len_field(12, _value_info("y", [2, 3])))
    return _int_field(1, 10) + _len_field(7, graph) + _len_field(8, _int_field(2, 17))


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    path = tmp_path_factory.mktemp("torch-program-module") / "add.onnx"
    path.write_bytes(_onnx_add_model())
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
