# SPDX-License-Identifier: Apache-2.0
"""`lowbit` packed weights at the Python boundary (audit parity-tests E, chunk 4): what the old package's
bindings/mojolearn/tests/test_lowbit_boundary.py::test_packed_containers_are_arrays (last at e8b04101e1^) checked
there and no current file did: a packed dict keeps its 2-D tensors packed and its others plain, and unpacking a
bfloat16 pack answers the format and float32 arrays. The packed words are the conformance cases
(python_capi/tests/conformance_generated.py lowbit.pack / unpack / materialize / is_packed) and
src/checks/native_tests/oracle_lowbit.mojo; the formats pack accepts are test_runtime_functions.py. The inputs are
exact in bfloat16, so the round trip returns them (no NumPy math).

PARALLEL PLAN: every test is independent (no shared state, no file written), so `pytest -n <cores>` splits them."""
import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

W = np.asarray([[1.0, 2.0, 0.5, -0.25], [4.0, -1.0, 0.125, 8.0]], dtype=np.float32)  # exact in bfloat16
N = np.asarray([0.5, -2.0, 1.0, 0.25], dtype=np.float32)  # 1-D: passes through


def _word(value):
    if isinstance(value, (str, bytes)):
        return value.decode() if isinstance(value, bytes) else value
    words = list(value)
    assert len(words) == 1, words
    return str(words[0])


def _flag(value):
    return bool(np.asarray(value).reshape(-1)[0])


@pytest.mark.parametrize("fmt", ["bfloat16"])
def test_pack_packs_matrices_and_passes_vectors(fmt):
    # (an int8 pack's codes travel with their exponents as a second named array: its words are the conformance
    # case of lowbit.unpack; is_packed of a bfloat16 word array is the old test's is_packed relation)
    packed = ml.lowbit.pack({"a": W, "n": N}, fmt).weights
    assert "a" in packed and "n" in packed
    assert _flag(ml.lowbit.is_packed(packed["a"])), "a 2-D tensor is packed"
    assert not _flag(ml.lowbit.is_packed(packed["n"])), "a 1-D tensor passes through unpacked"
    assert np.asarray(packed["n"]).tobytes() == N.tobytes()
    assert _word(ml.lowbit.format_of(packed)) == fmt


def test_unpack_of_a_bfloat16_pack_is_float32_and_names_the_format():
    packed = ml.lowbit.pack({"a": W}, "bfloat16").weights
    out = ml.lowbit.unpack(packed)
    assert _word(out.format) == "bfloat16"
    a = np.asarray(out.weights["a"])
    assert a.dtype == np.float32
    assert a.reshape(W.shape).tobytes() == W.tobytes()
