# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The parallel family's RUN plans (typed-core L6b): the partition words and
refusals of parallel/`parallel_shard_native_run.mojo`,
`parallel_byte_native_run.mojo`, `parallel_causal_native_run.mojo` and
`parallel_mlp_native_run.mojo`.

Each fixture is one typed step that needs no kernel. Independent
fixtures run across the host's cores. The drivers themselves are covered by the
C library's smokes (capi/tests/function_smoke.c replaying
capi/tests/function_estimator_cases_p1a.json / _p1b.json: each driver against the
plain one-device estimator; capi/tests/smoke_p1b.h, smoke_p1c2.h) and the
member cases py_distributed_ivf_* of capi/tests/member_cases_old_python.json
(the retired distributed IVF holder against the plain IVF index, GPU columns; the old
installed-wheel tests, bindings/mojolearn/tests/test_parallel_public_drivers.py
and siblings, went with the old package; last held at 838ad63a2e).

The IVF index over several devices has its own GPU check, ivf_parts_device.mojo
(the cut, the admission of an index in host memory, the merge).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from parallel.parallel_shard_native_run import ROOM_CELLS, reference_block_k, room_queries, ivf_parts_count
from ivf.ivf_entry_table import ivf_part_start
from parallel.parallel_byte_native_run import (
    PARALLEL_REPLICA, PARALLEL_MODEL_POOL, PARALLEL_OFFLOAD,
    byte_shape_admit, byte_tensor_count, byte_tensor_name, byte_tensor_shape, byte_registry_add,
    byte_profile_base, byte_optimizer_scalar_admit, byte_devices_admit, byte_pool_optimizer, byte_model_pool_admit,
)
from parallel.parallel_causal_native_run import causal_norm_rows, causal_primitive_device_at, causal_block_uses_options
from parallel.parallel_mlp_native_run import mlp_fold_on_host, mlp_shards_admit, mlp_fold_admit, mlp_tensor_count_admit

comptime PARALLEL_PLANS_RUN_FIXTURES = 5


def _refused(words: String, got: String, what: String) raises:
    require(got == words, what + " refusal wording: " + got)


def fixture(unit: Int) raises:
    if unit == 0:
        # reference and IVF partition words
        require(reference_block_k(5, 10, 13) == 3 and reference_block_k(2, 10, 13) == 2, "block k")
        require(ivf_parts_count(4, 3) == 3 and ivf_parts_count(2, 9) == 2, "ivf parts")
        require(ivf_part_start(0, 10, 3) == 0 and ivf_part_start(1, 10, 3) == 3 and ivf_part_start(3, 10, 3) == 10,
                "ivf part bounds")
        # the queries of one room: 2^27 candidates over 2 parts x 3 neighbors are 22369621 queries, 174762 whole blocks of
        # 128 of them; over 2^20 parts x 64, two queries, fewer than a block; over 2^14 x 2^14, none, so one
        require(room_queries(2, 3, 1, ROOM_CELLS) == 22369621 and room_queries(2, 3, 128, ROOM_CELLS) == 22369536,
                "room queries in blocks")
        require(room_queries(1 << 20, 64, 128, ROOM_CELLS) == 2 and room_queries(1 << 14, 1 << 14, 128, ROOM_CELLS) == 1,
                "room queries, few")
        # a bound of 9 candidates: one query of 3 parts x 3 neighbors a room
        require(room_queries(3, 3, 1, 9) == 1 and room_queries(3, 3, 1, 18) == 2, "room queries under a lowered bound")
    elif unit == 1:
        # byte-LM registry of the first profile
        byte_shape_admit(2, 32, 32, 4, 2, 8, 64, 256, False)
        require(byte_tensor_count(2) == 20, "tensor count")
        require(byte_tensor_name(0, 2) == "embed" and byte_tensor_name(19, 2) == "lm_head", "end names")
        require(byte_tensor_name(1, 2) == "block0.norm1_w" and byte_tensor_name(18, 2) == "block1.w_down", "block names")
        var k_shape = byte_tensor_shape(3, 2, 256, 32, 64, 2, 8)
        require(len(k_shape) == 2 and k_shape[0] == 16 and k_shape[1] == 32, "w_k shape")
        var down = byte_tensor_shape(9, 2, 256, 32, 64, 2, 8)
        require(len(down) == 2 and down[0] == 32 and down[1] == 64, "w_down shape")
        var norm = byte_tensor_shape(6, 2, 256, 32, 64, 2, 8)
        require(len(norm) == 1 and norm[0] == 32, "norm2 shape")
        require(byte_registry_add(5, down) == 5 + 32 * 64, "registry offset")
        require(byte_profile_base(2, 32, 32, 4, 2, 8, 64, 2, 256, False)
                == "mojolearn.byte-lm.b2-l32-d32-h4-kv2-ff64-v256-blocks2.fp32.v1", "first profile name")
        require(byte_profile_base(2, 32, 32, 4, 2, 8, 64, 2, 256, True)
                == "mojolearn.byte-lm.b2-l32-d32-h4-kv2-hd8-ff64-v256-blocks2.fp32.v2-lmhead-chunk256-v2",
                "chunked profile name")
        require(byte_profile_base(2, 32, 32, 4, 2, 8, 64, 3, 512, False)
                == "mojolearn.byte-lm.b2-l32-d32-h4-kv2-hd8-ff64-v512-blocks3.fp32.v3", "v3 profile name")
    elif unit == 2:
        # byte-LM refusals keep their words
        try:
            byte_shape_admit(2, 32, 33, 4, 2, 8, 64, 256, False)
            raise Error("accepted")
        except e:
            _refused("Byte-LM requires L <= 8192, DM = H*HD, H divisible by KV and even HD", String(e), "shape")
        try:
            byte_shape_admit(2, 32, 32, 4, 2, 8, 64, 1, True)
            raise Error("accepted")
        except e:
            _refused("chunked_lm_head_v2 requires vocabulary size >= 2", String(e), "chunked")
        byte_optimizer_scalar_admit("lr", Float32(0.001))
        try:
            byte_optimizer_scalar_admit("beta1", Float32(1.0))
            raise Error("accepted")
        except e:
            _refused("Byte-LM betas must remain in [0, 1) in float32", String(e), "betas")
        try:
            byte_optimizer_scalar_admit("momentum", Float32(0.5))
            raise Error("accepted")
        except e:
            _refused("Byte-LM first profile requires AdamW without clipping or SGD options", String(e), "sgd options")
    elif unit == 3:
        # byte-LM devices and pooling
        byte_devices_admit(PARALLEL_REPLICA, 2, 4)
        try:
            byte_devices_admit(PARALLEL_OFFLOAD, 2, 4)
            raise Error("accepted")
        except e:
            _refused("offloaded replay requires exactly one device", String(e), "offload devices")
        require(byte_pool_optimizer(PARALLEL_REPLICA, False, False), "replicas pool by default")
        require(not byte_pool_optimizer(PARALLEL_MODEL_POOL, False, False), "model pool does not pool")
        try:
            _ = byte_pool_optimizer(PARALLEL_OFFLOAD, True, True)
            raise Error("accepted")
        except e:
            _refused("pool_optimizer applies to schedule='replica' only", String(e), "pool optimizer")
        byte_model_pool_admit(PARALLEL_MODEL_POOL, 3, 2)
        byte_model_pool_admit(PARALLEL_REPLICA, 9, 0)
        try:
            byte_model_pool_admit(PARALLEL_MODEL_POOL, 4, 2)
            raise Error("accepted")
        except e:
            _refused("require 1 <= device count <= min(64, n_layers + 1)", String(e), "model pool devices")
    else:
        # causal and mlp words
        require(causal_norm_rows(96, 32) == 3, "norm rows")
        require(causal_primitive_device_at(True, 4) == 0 and causal_primitive_device_at(False, 4) == 3, "primitive device")
        require(causal_block_uses_options("transformer") and not causal_block_uses_options("mamba"), "block options")
        require(mlp_fold_on_host(True, False) and mlp_fold_on_host(False, True) and not mlp_fold_on_host(False, False),
                "fold route")
        mlp_shards_admit(1)
        mlp_fold_admit(1, 1)
        mlp_tensor_count_admit(2, 2)
        try:
            mlp_fold_admit(1, 0)
            raise Error("accepted")
        except e:
            _refused("ordered reduction needs nonempty gradient tensors", String(e), "empty fold")


def test_fixtures() raises:
    check_cases("fixture", PARALLEL_PLANS_RUN_FIXTURES, fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
