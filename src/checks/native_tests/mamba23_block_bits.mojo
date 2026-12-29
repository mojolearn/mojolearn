# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Mamba-2 and Mamba-3 block backward on the host column, hashed (lane neural-blocks-3, 2026-11-22).

The host column's Mamba-2 and Mamba-3 training backward is the device kernels' own source compiled for the
host column (`mamba/host/*_prefill_chain.mojo`, launches as host loops under `core/host_column.mojo`): the
block's forward stages and every gradient. When the block kernels move their math into shared bodies (one body per operation), these
words must not move: this check prints one digest per case over every gradient, and compares it with the
digest recorded below for this version (a product change that moves block bits records the new digests in
the same commit and says "bits change").

Cases: Mamba-2 corpus 1 (B 2, L 4, d_model 32), 2 (B 3, L 4, d_model 64), 4 (B 1, L 257, d_model 64: the
first chunk crossing); Mamba-3 corpus 1, 2 and 5 (B 1, L 65, d_model 64). The output cotangent is the
signed sixteenths ((7919 i) mod 33 - 16) / 16, exact in float32.

test_projection_workspaces: the scratch the projections' gradient products ask for, of Mamba-1, 2 and 3, against
sizes worked by hand (no buffer is made). Its fault arms are autograd/sabotage/m{1,2,3}_bwd_ws_from_forward.patch.
"""
from std.memory import bitcast
from std.testing import TestSuite
from autograd.kernels.mamba1_proj import (
    PROJ_IN, PROJ_OUT, mamba_backward_proj_a_workspace_max_floats, mamba_backward_proj_b_workspace_max_floats,
)
from autograd.kernels.mamba2_proj import (
    PROJ2_IN, PROJ2_OUT, mamba2_backward_proj_a_workspace_max_floats, mamba2_backward_proj_b_workspace_max_floats,
)
from autograd.kernels.mamba3_proj import (
    PROJ3_IN, PROJ3_OUT, mamba3_backward_proj_a_workspace_max_floats, mamba3_backward_proj_b_workspace_max_floats,
)
from mamba.mamba1_shape import MambaDims
from mamba.mamba2_shape import Mamba2Dims
from mamba.mamba3_shape import Mamba3Dims
from mamba.checks.mamba2_fixture import m2_case_weights, m2_case_x, m2_corpus_case
from mamba.checks.mamba3_fixture import m3_case_weights, m3_case_x, m3_corpus_case
from mamba.host.mamba2_prefill_chain import mamba2_prefill_backward
from mamba.host.mamba3_prefill_chain import mamba3_prefill_backward


def _mix(mut digest: UInt64, values: List[Float32]):
    for i in range(len(values)):
        digest = (digest ^ UInt64(bitcast[DType.uint32](values[i]))) * UInt64(1099511628211)


def _cot(n: Int) -> List[Float32]:
    var out = List[Float32](capacity=n)
    for i in range(n):
        out.append(Float32((i * 7919) % 33 - 16) / Float32(16))
    return out^


def _pinned(name: String) -> UInt64:
    """This version's recorded digest of a case (0: none recorded yet; the run prints it). Recorded on the
    CPU column (cpc2, 2026-11-22), equal before and after the Mamba-3 trapezoid bodies (lane
    neural-blocks-3-m3)."""
    # Mamba-2: equal before (c6be64e144) and after the SSD bodies (lane neural-blocks-3, a89a173b60, 9e745eb1a8)
    if name == "m2_base_b2_l4_d32":
        return UInt64(14912188677600475767)
    if name == "m2_base_b3_l4_d64":
        return UInt64(10523122758857245856)
    if name == "m2_base_b1_l257_d64":
        return UInt64(3193373610580126618)
    if name == "m3_base_b2_l4_d32":
        return UInt64(7573674033153616323)
    if name == "m3_base_b3_l4_d64":
        return UInt64(6538667904596569363)
    if name == "m3_base_b1_l65_d64":
        return UInt64(3872673350742692436)
    return UInt64(0)


def _check(name: String, digest: UInt64) raises:
    print("MAMBA23_BITS", name, "digest", digest)
    var pinned = _pinned(name)
    if pinned != 0 and pinned != digest:
        raise Error(name + ": digest " + String(digest) + " is not this version's recorded " + String(pinned))


def _m2(k: Int) raises:
    var c = m2_corpus_case(k)
    var w = m2_case_weights(k)
    var x = m2_case_x(k)
    var g = mamba2_prefill_backward(w, x, _cot(len(x)), c.b, c.l, c.dt_lo, c.dt_hi)
    var d = UInt64(1469598103934665603)
    _mix(d, g.x)
    _mix(d, g.block_norm_weight)
    _mix(d, g.in_proj_weight)
    _mix(d, g.conv1d_weight)
    _mix(d, g.conv1d_bias)
    _mix(d, g.dt_bias)
    _mix(d, g.A_log)
    _mix(d, g.D)
    _mix(d, g.norm_weight)
    _mix(d, g.out_proj_weight)
    _check(String(c.name), d)


def _m3(k: Int) raises:
    var c = m3_corpus_case(k)
    var w = m3_case_weights(k)
    var x = m3_case_x(k)
    var g = mamba3_prefill_backward(w, x, _cot(len(x)), c.b, c.l)
    var d = UInt64(1469598103934665603)
    _mix(d, g.x)
    _mix(d, g.block_norm_weight)
    _mix(d, g.in_proj_weight)
    _mix(d, g.dt_bias)
    _mix(d, g.B_norm_weight)
    _mix(d, g.C_norm_weight)
    _mix(d, g.B_bias)
    _mix(d, g.C_bias)
    _mix(d, g.D)
    _mix(d, g.out_proj_weight)
    _check(String(c.name), d)


def test_mamba2_block_bits() raises:
    _m2(1)
    _m2(2)
    _m2(4)


def test_mamba3_block_bits() raises:
    _m3(1)
    _m3(2)
    _m3(5)


def _floats(name: String, got: Int, want: Int) raises:
    if got != want:
        raise Error(name + ": " + String(got) + " floats of scratch, by hand " + String(want))


def test_projection_workspaces() raises:
    """A gradient's product is not made at the forward's shape, so neither is its scratch (sized from the forward it
    is written past its end). A product (rows, columns, summed length k) whose k is over 384 is folded from
    ceil(k / 128) parts of the whole output: rows x columns x parts floats; the forward of every case below has k
    under 129, one part and no scratch (1 float).
      out_proj's weight gradient, 512 tokens, d_model 32 (d_inner 64): (32, 64, 512), 4 parts: 32 x 64 x 4 = 8192.
      in_proj's activation gradient, 16 tokens, k its output width:
        Mamba-1, d_model 128: 4 x 128 = 512, 4 parts: 16 x 128 x 4 = 8192;
        Mamba-2, d_model 32: 2 x 64 + 2 x 128 + 1 = 385, 4 parts: 16 x 32 x 4 = 2048;
        Mamba-3, d_model 32: 2 x 64 + 2 x 128 + 3 + 32 = 419, 4 parts: 16 x 32 x 4 = 2048."""
    var d1 = MambaDims.of(32)
    var d2 = Mamba2Dims.of(32)
    var d3 = Mamba3Dims.of(32)
    _floats("mamba1 out_proj dW", mamba_backward_proj_b_workspace_max_floats(PROJ_OUT, d1, 512), 8192)
    _floats("mamba2 out_proj dW", mamba2_backward_proj_b_workspace_max_floats(PROJ2_OUT, d2, 512), 8192)
    _floats("mamba3 out_proj dW", mamba3_backward_proj_b_workspace_max_floats(PROJ3_OUT, d3, 512), 8192)
    _floats("mamba1 in_proj dX", mamba_backward_proj_a_workspace_max_floats(PROJ_IN, MambaDims.of(128), 16), 8192)
    _floats("mamba2 in_proj dX", mamba2_backward_proj_a_workspace_max_floats(PROJ2_IN, d2, 16), 2048)
    _floats("mamba3 in_proj dX", mamba3_backward_proj_a_workspace_max_floats(PROJ3_IN, d3, 16), 2048)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
