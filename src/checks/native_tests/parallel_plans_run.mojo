# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The parallel family's RUN plans without Python (typed-core L6b): the routes,
partition words and refusals the parallel doors moved out of UNPACK and PACK
(`bindings/parallel_shard_native_run.mojo`, `parallel_shard_common_run.mojo`,
`parallel_byte_native_run.mojo`, `parallel_causal_native_run.mojo`,
`parallel_forecast_native_run.mojo`, `parallel_neighbor_worker_run.mojo`,
`parallel_mlp_native_run.mojo`, `parallel_public_result_run.mojo`).

Each fixture is one typed step that needs no kernel image and no worker pool:
the door calls the same functions with the words it unpacked. Independent
fixtures run across the host's cores. The drivers themselves are covered by the
C library's smokes (capi/tests/function_smoke.c replaying
capi/tests/function_estimator_cases_p1a.json / _p1b.json: each driver against the
plain one-device estimator; capi/tests/smoke_p1b.h, smoke_p1c2.h) and the
member cases py_distributed_ivf_* of capi/tests/member_cases_old_python.json
(the retired distributed IVF holder against the plain IVF index, GPU columns; the old
installed-wheel tests, bindings/mojolearn/tests/test_parallel_public_drivers.py
and siblings, went with the old package; last held at 838ad63a2e).

Unit 8 (old-python-core r4 F, 2026-12-08, from the old test_distributed_ivf.py's
synthetic index: 7 stored rows in 3 lists, offsets [0, 3, 3, 7], ids
[1, 4, 6, 0, 2, 3, 5]): the distributed IVF plan
(ivf/index_arrays_impl.mojo `ivf_shard_plan_host`) over 2 shards plans it
(status 0; shard 0 holds rows 0 .. 2 = ids 1, 4, 6, shard 1 rows 3 .. 6 = ids
0, 2, 3, 5: map [1, 4, 6, 0, 2, 3, 5], each row's rank in its shard
[0, 1, 2, 0, 1, 2, 3], the shards' clipped offsets [0, 3, 3, 3] and
[0, 0, 0, 4], worked by hand from the definition); a repeated id is refused
before any partition (status 1, "permutation" words); offsets with a negative
first, a last past the rows or a decreasing pair are refused, never clipped
into a plan (status 2, "invalid global IVF list offsets").
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from core.hostptr import i32_ptr
from core.hotpath_impl import HP_I32, HP_U32
from parallel.parallel_shard_native_run import (
    shard_member_host, shard_store_once, scaler_result_method, gpc_ovr_columns, gpc_predict_plan,
    forest_rebased_length, reference_ids_code, reference_block_k, reference_block_bytes, query_ranges_nonempty,
    ivf_parts_count, ivf_part_start, ivf_map_address, ivf_cosine_finalize, ivf_offsets_admit,
)
from ivf.index_arrays_impl import ivf_shard_plan_host
from parallel.parallel_shard_common_run import shard_wave_end, shard_worker_of
from parallel.parallel_byte_native_run import (
    PARALLEL_REPLICA, PARALLEL_MODEL_POOL, PARALLEL_OFFLOAD,
    byte_shape_admit, byte_tensor_count, byte_tensor_name, byte_tensor_shape, byte_registry_add,
    byte_profile_base, byte_optimizer_scalar_admit, byte_devices_admit, byte_pool_optimizer, byte_model_pool_admit,
)
from parallel.parallel_causal_native_run import causal_norm_rows, causal_primitive_device_at, causal_block_uses_options
from parallel.parallel_forecast_native_run import (
    forecast_shard_width, forecast_worker_slot, forecast_hw_one_series, forecast_member_host,
)
from parallel.parallel_neighbor_worker_run import (
    NEIGHBOR_VOTE_REGRESS, NEIGHBOR_VOTE_CLASSIFY, neighbor_knn_rbc, neighbor_ids_dtype, neighbor_vote_route,
)
from parallel.parallel_mlp_native_run import mlp_fold_on_host, mlp_shards_admit, mlp_fold_admit, mlp_tensor_count_admit
from parallel.parallel_public_result_run import parallel_result_widen_ndarray, parallel_result_widen_array

comptime PARALLEL_PLANS_RUN_FIXTURES = 9


def _refused(words: String, got: String, what: String) raises:
    require(got == words, what + " refusal wording: " + got)


def _same_i32(got: List[Int32], want: List[Int32]) -> Bool:
    if len(got) != len(want):
        return False
    for i in range(len(want)):
        if got[i] != want[i]:
            return False
    return True


def _ivf_plan(mut ids: List[Int32], mut offsets: List[Int32], shards: Int, mut loc: List[Int32],
              mut mp: List[Int32], mut soff: List[Int32]) raises -> Int:
    """`ivf_shard_plan_host` over host lists: the status; `loc`, `mp` and `soff` receive the plan."""
    var n = len(ids)
    loc = List[Int32](length=n, fill=Int32(-9))
    mp = List[Int32](length=n, fill=Int32(-9))
    soff = List[Int32](length=shards * len(offsets), fill=Int32(-9))
    return ivf_shard_plan_host(
        i32_ptr(Int(ids.unsafe_ptr())), i32_ptr(Int(offsets.unsafe_ptr())), i32_ptr(Int(soff.unsafe_ptr())),
        i32_ptr(Int(loc.unsafe_ptr())), i32_ptr(Int(mp.unsafe_ptr())), n, len(offsets) - 1, shards)


def _ivf_status(var ids: List[Int32], var offsets: List[Int32]) raises -> Int:
    var loc = List[Int32]()
    var mp = List[Int32]()
    var soff = List[Int32]()
    return _ivf_plan(ids, offsets, 2, loc, mp, soff)


def fixture(unit: Int) raises:
    if unit == 0:
        # shard driver routes and partition words
        require(not shard_member_host(False, True, 1), "member without cpu stays on the GPUs")
        require(shard_member_host(True, True, 1), "cpu member in a GPU process runs a host pool")
        require(not shard_member_host(True, True, 0), "cpu member on a CPU-only install keeps its pool")
        require(shard_member_host(True, False, -1), "cpu member without a recorded key runs a host pool")
        require(shard_store_once(5, 4) and not shard_store_once(4, 4), "store once only with more blocks than workers")
        require(shard_wave_end(4, 4, 10) == 8 and shard_wave_end(8, 4, 10) == 10, "wave ends")
        require(shard_worker_of(5, 4) == 1, "block placement")
        require(scaler_result_method(True) == "inverse_transform" and scaler_result_method(False) == "transform",
                "scaler result method")
        var empty = List[Int]()
        query_ranges_nonempty(empty)
        require(len(empty) == 2 and empty[0] == 0 and empty[1] == 0, "empty query sends one empty block")
        var some: List[Int] = [0, 3]
        query_ranges_nonempty(some)
        require(len(some) == 2 and some[1] == 3, "nonempty ranges kept")
    elif unit == 1:
        # GPC columns and predict plan
        var two = gpc_ovr_columns(2)
        require(len(two) == 1 and two[0] == 1, "two classes fit class 1 alone")
        var three = gpc_ovr_columns(3)
        require(len(three) == 3 and three[2] == 2, "one-vs-rest columns")
        var p = gpc_predict_plan(True, 2)
        require(p.binary and p.want_proba and p.out_kind == 2, "binary predict_proba plan")
        p = gpc_predict_plan(False, 2)
        require(p.binary and not p.want_proba and p.out_kind == 1, "binary predict plan")
        p = gpc_predict_plan(False, 3)
        require(not p.binary and p.want_proba and p.out_kind == 0, "multiclass predict plan")
    elif unit == 2:
        # forest, reference and IVF words
        require(forest_rebased_length(10, 3) == 8, "rebased offsets length")
        require(reference_ids_code("<i4") == HP_I32 and reference_ids_code("<u4") == HP_U32, "id widen codes")
        require(reference_block_k(5, 10, 13) == 3 and reference_block_k(2, 10, 13) == 2, "block k")
        require(reference_block_bytes(10, 13, 4) == 48, "block bytes")
        require(ivf_parts_count(4, 3) == 3 and ivf_parts_count(2, 9) == 2, "ivf parts")
        require(ivf_part_start(0, 10, 3) == 0 and ivf_part_start(1, 10, 3) == 3 and ivf_part_start(3, 10, 3) == 10,
                "ivf part bounds")
        require(ivf_map_address(0, 7, 9) == 9 and ivf_map_address(2, 7, 9) == 7, "ivf map address")
        require(ivf_cosine_finalize(1) and not ivf_cosine_finalize(0), "ivf cosine finalize")
    elif unit == 3:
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
    elif unit == 4:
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
    elif unit == 5:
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
    elif unit == 6:
        # causal, forecast and mlp words
        require(causal_norm_rows(96, 32) == 3, "norm rows")
        require(causal_primitive_device_at(True, 4) == 0 and causal_primitive_device_at(False, 4) == 3, "primitive device")
        require(causal_block_uses_options("transformer") and not causal_block_uses_options("mamba"), "block options")
        var ranges: List[Int] = [0, 3, 3, 5]
        require(forecast_shard_width(ranges) == 3 and forecast_shard_width(List[Int]()) == 0, "shard width")
        require(forecast_worker_slot(5, 2) == 2, "worker slot")
        require(forecast_hw_one_series(4, 5) and not forecast_hw_one_series(4, 6), "one-series block")
        require(forecast_member_host(True, True) and not forecast_member_host(True, False), "forecast route")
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
    elif unit == 7:
        # neighbors routes and the public result widening
        require(neighbor_knn_rbc("rbc") and not neighbor_knn_rbc("brute"), "rbc route")
        require(neighbor_ids_dtype(True) == "<i4" and neighbor_ids_dtype(False) == "<u4", "ids dtype")
        require(neighbor_vote_route(True, False, "predict") == NEIGHBOR_VOTE_REGRESS, "regress vote")
        require(neighbor_vote_route(False, True, "predict_proba") == NEIGHBOR_VOTE_CLASSIFY, "classify vote")
        try:
            _ = neighbor_vote_route(True, False, "predict_proba")
            raise Error("accepted")
        except e:
            _refused("ValueError: unsupported reference-sharded vote", String(e), "vote")
        require(parallel_result_widen_ndarray(True, "f", 4) and not parallel_result_widen_ndarray(True, "f", 8),
                "ndarray widening")
        require(not parallel_result_widen_ndarray(False, "f", 4) and not parallel_result_widen_ndarray(True, "i", 4),
                "ndarray kept")
        require(parallel_result_widen_array(True, "<f4") and not parallel_result_widen_array(True, "<f8"),
                "array widening")
    else:
        # the distributed IVF plan of the synthetic index (the docstring's unit 8)
        var ids: List[Int32] = [1, 4, 6, 0, 2, 3, 5]
        var offsets: List[Int32] = [0, 3, 3, 7]
        var loc = List[Int32]()
        var mp = List[Int32]()
        var soff = List[Int32]()
        require(_ivf_plan(ids, offsets, 2, loc, mp, soff) == 0, "ivf plan of a valid index")
        var want_map: List[Int32] = [1, 4, 6, 0, 2, 3, 5]
        var want_loc: List[Int32] = [0, 1, 2, 0, 1, 2, 3]
        var want_soff: List[Int32] = [0, 3, 3, 3, 0, 0, 0, 4]
        require(_same_i32(mp, want_map), "ivf shard maps")
        require(_same_i32(loc, want_loc), "ivf row ranks")
        require(_same_i32(soff, want_soff), "ivf shard offsets")
        var repeated: List[Int32] = [1, 4, 6, 0, 2, 3, 1]
        var good_offsets: List[Int32] = [0, 3, 3, 7]
        require(_ivf_status(repeated^, good_offsets^) == 1, "a repeated id is not a permutation")
        var negative: List[Int32] = [-1, 3, 3, 7]
        var past: List[Int32] = [0, 3, 3, 8]
        var decreasing: List[Int32] = [0, 4, 3, 7]
        var ids_a: List[Int32] = [1, 4, 6, 0, 2, 3, 5]
        var ids_b: List[Int32] = [1, 4, 6, 0, 2, 3, 5]
        var ids_c: List[Int32] = [1, 4, 6, 0, 2, 3, 5]
        require(_ivf_status(ids_a^, negative^) == 2, "a negative first offset is refused")
        require(_ivf_status(ids_b^, past^) == 2, "a last offset past the rows is refused")
        require(_ivf_status(ids_c^, decreasing^) == 2, "decreasing offsets are refused")
        ivf_offsets_admit(0)
        try:
            ivf_offsets_admit(1)
            raise Error("accepted")
        except e:
            _refused("ValueError: IVF original IDs must be a permutation of stored row IDs", String(e),
                     "ivf permutation")
        try:
            ivf_offsets_admit(2)
            raise Error("accepted")
        except e:
            _refused("ValueError: invalid global IVF list offsets", String(e), "ivf offsets")


def test_fixtures() raises:
    check_cases("fixture", PARALLEL_PLANS_RUN_FIXTURES, fixture)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
