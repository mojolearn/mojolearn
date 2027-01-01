# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of three runtime fixes that only the C smoke caught (lane verify-forms, 2026-12-08; lane coverage
round 4's "C-smoke-only" list), each the Mojo driver of its fault arm in tools/identity_lanes/native_faults.checks
(block verify-forms), run through the same core steps the C entries run:

  - set_params on a holder whose nested estimator the caller freed (lane rt2 (1), core/member_host_params.mojo
    `_refreshed` reading the record's own handle through `tree_nested_of_held`; capi/tests/smoke_wire6.h:98-121
    `wire6_hold`): SplitConformalRegressor(estimator=LinearRegression()) made by name, the LinearRegression freed at
    once (the conformal state holds it: the free is deferred), set_params(estimator__fit_intercept=False) admitted and
    read back (arm core/sabotage/c_set_params_held_strict.patch refuses the held handle);
  - a SAME output's values-only sparse dst (lane rt-seq, core/sparse_admit.mojo `sparse_dst_desc_read`;
    capi/tests/smoke_sparse.h's CSC Log1pTransformer): a CSC descriptor with NULL pointers and indices is admitted as
    a dst and refused as an X (arm core/sabotage/c_sparse_dst_structure.patch refuses the dst too);
  - GaussianProcessRegressor's handle-valued kernel_ (lane rt-classical, gaussian_process/gp_member.mojo
    `_kernel_spec`; capi/tests/smoke_lacka.h:253-281): the default GP fitted on six rows answers kernel_ as a new
    state of class Product (ConstantKernel * RBF), made by core/member_host_door.mojo `member_host_attribute_state`
    as mojolearn_estimator_result makes it (arm gaussian_process/sabotage/c_gp_kernel_spec_kind.patch names the next
    kernel kind).

The index base (lane split-coremove, 2026-12-08; capi/tests/smoke_index_base.h): OPTICS ordering_ / predecessor_ read
at base 0 and with core/index_base.mojo `index_base_add` at base 1 (`test_index_base_positions`; arm
capi/sabotage/c_index_base_not_applied.patch adds 0).

The fourth C-smoke-only fix, CausalLM.generate's ids (transformer/causal_member.mojo, arm
transformer/sabotage/c_generate_ids_shift.patch), and GenerationStream.read's ids (arm
transformer/sabotage/c_stream_ids_shift.patch): lane leftovers-b moved the member's RESULT steps into
`lm_causal_generate_ids` / `lm_causal_stream_ids` (the member calls them), which test_causal_lm_generate_and_stream_ids
drives on a tiny in-memory model built here (the weights a CausalLM's load_state_dict delivers; no checkpoint on disk).
The index base of a 1-based state's positions (lane wiring-core; capi/tests/smoke_index_base.h): old-python-core r4 R
moved the C library's `_add_base` into the core as core/index_base.mojo `index_base_add` (the one body), which
test_index_base_add_body drives (arm capi/sabotage/c_index_base_not_applied.patch adds 0 to int32 / int64 positions).
A streamed recurrent classifier's dict class_weight (lane w80a-r; core/member_host_door.mojo `_cw_stream_table`):
keys that reach no class index write the empty table, so the member refuses them in scikit-learn's words
(test_streamed_class_weight_keys_reaching_no_class).

Modelled on checks/native_tests/parity_core_reads_check.mojo (the form) and core/core_verify.mojo `_made` /
`_fixture_fit` (a state made by name and fitted through `member_state_fit`). Light fixtures (a few values); three
independent tests of one construction each: nothing to split.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.abi.abi_core import MemberCall, MemberMatrix, MEMBER_OP_FREE, member_call
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.member_dtypes import MEMBER_I64
from core.index_base import index_base_add
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_attribute_find
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_BOOL
from core.member_state_ops import (
    member_state_new_named, member_state_free, member_state_nested_of, member_state_fit, member_state_hold_callers,
)
from core.member_state_table import member_state_find
from core.member_dtypes import MEMBER_I64
from core.member_host_params import member_host_set_params, member_host_param_value
from core.member_host_door import member_host_attribute_state
# lane w80a-r: a streamed fit's class_weight table (`_cw_stream_table`) from a dict read against the schema once
from core.member_host_door import _cw_stream_table
from core.member_schema import schema_given
from core.member_schema_types import SCHEMA_VALUE_DICT, SCHEMA_PACK_FIT_OPTION, SCHEMA_DICT_NAMES
from core.sparse_admit import sparse_dst_desc_read, sparse_desc_read, SPARSE_CSC
# lane leftovers-b: CausalLM.generate / GenerationStream.read's RESULT steps on a tiny in-memory model
from core.result_store import ResultArray
from transformer.hf_config_plan import hf_plan_for
from transformer.causal_lm_core import (
    CausalCoreModel, CausalOptions, CausalTensor, causal_plan_view, causal_plan_checkpoint_names, causal_core_build,
    causal_stream_new,
)
from transformer.causal_member import lm_causal_generate_ids, lm_causal_stream_ids, lm_causal_step_logits
# lane split-coremove (2026-12-08): the index base's Mojo driver (capi/tests/smoke_index_base.h, OPTICS positions)
from core.member_dtypes import MEMBER_I64
from core.member_schema_run import schema_attribute_read, schema_attribute_copy
from core.member_schema_types import SCHEMA_VALUE_INT
from core.index_base import index_base_add


def _made(name: String, keys: List[String], values: List[SchemaValue]) raises -> Int:
    """Schema estimator `name` made by name and minted (core/core_verify.mojo `_made`'s core step)."""
    var index = schema_find(name)
    require(index >= 0, "no estimator named " + name + " in the core schema")
    return member_state_new_named(index, keys, values)


def _family(name: String) raises -> Int:
    return schema_estimator_ref(schema_find(name))[].family


def test_set_params_held_nested() raises:
    var lr = _made(String("LinearRegression"), List[String](), List[SchemaValue]())
    var handles: List[Int64] = [Int64(lr)]
    var given = SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())
    given.nested.append(member_state_nested_of(Int64(lr)))
    var keys: List[String] = [String("estimator")]
    var values = List[SchemaValue]()
    values.append(given^)
    var holder = _made(String("SplitConformalRegressor"), keys, values)
    # the C caller frees its estimator at once: the conformal state holds it (the free is deferred)
    member_state_free(_family(String("LinearRegression")), lr)
    var entry = member_state_find(holder)
    var set_keys: List[String] = [String("estimator__fit_intercept")]
    var set_values = List[SchemaValue]()
    set_values.append(SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String("")))
    try:
        # capi mojolearn_estimator_set_params' core steps
        member_host_set_params(entry[].plan, entry[].state, entry[].record, set_keys, set_values)
        member_state_hold_callers(entry)
    except error:
        member_state_free(_family(String("SplitConformalRegressor")), holder)
        raise Error("set_params(estimator__fit_intercept=False) on a holder of a freed (held) estimator refused: "
            + String(error))
    var got = member_host_param_value(entry[].record, String("estimator__fit_intercept"))
    member_state_free(_family(String("SplitConformalRegressor")), holder)
    require(got.number == 0.0, "set_params reached the held estimator (estimator__fit_intercept "
        + String(got.number) + ", want 0)")


def test_sparse_dst_values_only() raises:
    # a 3 x 2 CSC dst of two stored values: its data given, its pointers and indices NULL (the caller keeps X's
    # structure); the descriptor's twelve words (capi/mojolearn_core.h mojolearn_sparse)
    var data: List[Float32] = [1.0, 2.0]
    var words = List[Int64](length=12, fill=Int64(0))
    words[0] = Int64(SPARSE_CSC)
    words[1] = 3
    words[2] = 2
    words[3] = 2
    words[4] = Int64(Int(data.unsafe_ptr()))
    words[5] = Int64(MEMBER_F32)
    words[7] = Int64(MEMBER_I32)
    words[9] = Int64(MEMBER_I32)
    var d = sparse_dst_desc_read(Int(words.unsafe_ptr()), 3, 2, String("Log1pTransformer"))
    require(d.nnz == 2 and d.indices == 0 and d.pointers == 0, "a values-only CSC dst read back")
    var refused = False
    try:
        _ = sparse_desc_read(Int(words.unsafe_ptr()), 3, 2, String("Log1pTransformer"))
    except error:
        refused = String(error).find("names its pointers and indices") >= 0
    require(refused, "a sparse X with NULL pointers and indices is refused in its words")
    _ = len(words)  # read through the address above
    _ = len(data)


def test_index_base_add_body() raises:
    # the index base of a 1-based state's positions (lane wiring-core; core/index_base.mojo
    # `index_base_add`, which the C library calls for every positions attribute, method output and RESULT
    # field; capi/tests/smoke_index_base.h drives it through OPTICS ordering_ / predecessor_): base 1 adds one to every
    # int32 and int64 position >= 0, the core's none word -1 staying -1 in every base (Andrew, 2026-12-09, decided item
    # 4; lane thin6-core 2ef23d2f87: core/index_base.mojo module note; lane nf-rest, 2026-12-12: this case still
    # expected -1 to become 0); base 0 leaves them as they are
    var p64: List[Int64] = [-1, 0, 4]
    var p32: List[Int32] = [-1, 0, 4]
    index_base_add(Int(p64.unsafe_ptr()), 3, MEMBER_I64, 1)
    index_base_add(Int(p32.unsafe_ptr()), 3, MEMBER_I32, 1)
    require(p64[0] == -1 and p64[1] == 1 and p64[2] == 5, "int64 positions at base 1 are the core's plus one")
    require(p32[0] == -1 and p32[1] == 1 and p32[2] == 5, "int32 positions at base 1 are the core's plus one")
    index_base_add(Int(p64.unsafe_ptr()), 3, MEMBER_I64, 0)
    require(p64[0] == -1 and p64[1] == 1 and p64[2] == 5, "int64 positions at base 0 are unchanged")
    _ = len(p64)  # written through the addresses above
    _ = len(p32)


def test_gp_kernel_handle() raises:
    var gp = _made(String("GaussianProcessRegressor"), List[String](), List[SchemaValue]())
    var family = _family(String("GaussianProcessRegressor"))
    var x: List[Float32] = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    var y: List[Float32] = [0.0, 0.25, 0.75, 0.5, 1.0, 1.25]
    var name = String("")
    try:
        var entry = member_state_find(gp)
        var call = MemberCall(entry[].plan.route, entry[].state)
        call.x = MemberMatrix(Int(x.unsafe_ptr()), 6, 1, MEMBER_F32)
        call.y = MemberMatrix(Int(y.unsafe_ptr()), 6, 1, MEMBER_F32)
        call.weights = MemberMatrix()
        call.classes = 0
        call.flags = 0
        call.fit_output = 0
        member_state_fit(entry, call, 0, 6, 1, List[String](), List[SchemaValue]())
        _ = len(x)  # read through the fit's views
        _ = len(y)
        ref e = schema_estimator_ref(entry[].record.index)[]
        var which = schema_attribute_find(e, String("kernel_"))
        require(which >= 0, "GaussianProcessRegressor has an attribute kernel_")
        var made = member_host_attribute_state(entry[].plan, entry[].record, entry[].state, e, which, -1)
        name = made.record.name.copy()
        var free = MemberCall(made.plan.route, made.state)
        _ = member_call(made.plan.member, MEMBER_OP_FREE, free)
    except error:
        member_state_free(family, gp)
        raise error^
    member_state_free(family, gp)
    require(name == "Product", "GaussianProcessRegressor.kernel_ is a " + name + ", want Product")


# lane split-coremove (2026-12-08): THE INDEX BASE's Mojo driver (capi/tests/smoke_index_base.h; arm
# capi/sabotage/c_index_base_not_applied.patch). The conformance fixture (capi/tests/conformance.d' F
# record, the C smoke's MOJOLEARN_CONFORMANCE_X: 12 rows x 3, two groups of six around 0 and 10); OPTICS(min_samples=3) fitted once; its
# "positions" attributes ordering_ and predecessor_ (core/schema/xcluster.json, I32 [n]) read as the C entry
# mojolearn_estimator_attribute reads them (schema_attribute_read, schema_attribute_copy as stored and as I64) at base
# 0, and with core/index_base.mojo `index_base_add` applied at base 1 (the C entry's step for a state of base 1):
# every element at base 1 is base 0's plus one, the core's "none" -1 (predecessor_ of the ordering's first row) is 0.
# labels_ is no positions attribute.
comptime _IB_ROWS = 12
comptime _IB_COLS = 3


def _ib_read(entry_index: Int, state: Int, name: String, as_i64: Bool) raises -> List[Int64]:
    """Attribute `name` of the fitted OPTICS state read into int64 words: as stored (I32) or converted to I64."""
    var entry = member_state_find(state)
    ref e = schema_estimator_ref(entry_index)[]
    var which = schema_attribute_find(e, name)
    require(which >= 0, "OPTICS has an attribute " + name)
    require(e.attributes[which].positions, "OPTICS." + name + " is a positions attribute")
    var attr = schema_attribute_read(entry[].plan, entry[].record, entry[].state, e, which)
    var n = attr.rows * max(attr.cols, 1)
    require(n == _IB_ROWS, "OPTICS." + name + " holds " + String(n) + " values, not 12")
    var out = List[Int64](length=n, fill=Int64(0))
    if as_i64:
        schema_attribute_copy(attr, Int(out.unsafe_ptr()), n * 8, MEMBER_I64)
    else:
        var narrow = List[Int32](length=n, fill=Int32(0))
        schema_attribute_copy(attr, Int(narrow.unsafe_ptr()), n * 4, -1)
        for i in range(n):  # small-loop(twelve positions)
            out[i] = Int64(narrow[i])
    return out^


def _ib_based(entry_index: Int, state: Int, name: String, as_i64: Bool) raises -> List[Int64]:
    """The same read at base 1: the copy in the caller's dtype, then `index_base_add` once over it (the C entry's
    order: schema_attribute_copy, then `_add_base` with the dst dtype, or the stored dtype for -1)."""
    var entry = member_state_find(state)
    ref e = schema_estimator_ref(entry_index)[]
    var which = schema_attribute_find(e, name)
    var attr = schema_attribute_read(entry[].plan, entry[].record, entry[].state, e, which)
    var n = attr.rows * max(attr.cols, 1)
    var out = List[Int64](length=n, fill=Int64(0))
    if as_i64:
        schema_attribute_copy(attr, Int(out.unsafe_ptr()), n * 8, MEMBER_I64)
        index_base_add(Int(out.unsafe_ptr()), n, MEMBER_I64, 1)
    else:
        var narrow = List[Int32](length=n, fill=Int32(0))
        schema_attribute_copy(attr, Int(narrow.unsafe_ptr()), n * 4, -1)
        index_base_add(Int(narrow.unsafe_ptr()), n, attr.dtype, 1)
        for i in range(n):  # small-loop(twelve positions)
            out[i] = Int64(narrow[i])
    return out^


def test_index_base_positions() raises:
    var keys: List[String] = [String("min_samples")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(3), String("")))
    var index = schema_find(String("OPTICS"))
    var state = _made(String("OPTICS"), keys, values)
    var family = _family(String("OPTICS"))
    var x: List[Float32] = [-0.25, 0.0, 0.25, 0.0, 0.25, -0.25, 0.25, -0.25, 0.0, -0.25, 0.0, 0.25, 0.0, 0.25, -0.25,
                            0.25, -0.25, 0.0, 9.75, 10.0, 10.25, 10.0, 10.25, 9.75, 10.25, 9.75, 10.0, 9.75, 10.0, 10.25,
                            10.0, 10.25, 9.75, 10.25, 9.75, 10.0]
    var bad = 0
    var none = 0
    try:
        var entry = member_state_find(state)
        var call = MemberCall(entry[].plan.route, entry[].state)
        call.x = MemberMatrix(Int(x.unsafe_ptr()), _IB_ROWS, _IB_COLS, MEMBER_F32)
        call.y = MemberMatrix()
        call.weights = MemberMatrix()
        call.classes = 0
        call.flags = 0
        call.fit_output = 0
        member_state_fit(entry, call, 0, _IB_ROWS, _IB_COLS, List[String](), List[SchemaValue]())
        _ = len(x)  # read through the fit's views
        ref e = schema_estimator_ref(index)[]
        var lw = schema_attribute_find(e, String("labels_"))
        require(lw < 0 or not e.attributes[lw].positions, "OPTICS.labels_ is no positions attribute")
        var names: List[String] = [String("ordering_"), String("predecessor_")]
        for a in range(len(names)):  # small-loop(two attributes)
            for wide in range(2):  # small-loop(as stored, as I64)
                var base0 = _ib_read(index, state, names[a], wide == 1)
                var base1 = _ib_based(index, state, names[a], wide == 1)
                for i in range(_IB_ROWS):  # small-loop(twelve positions)
                    require(base0[i] >= -1 and base0[i] < _IB_ROWS, "OPTICS." + names[a] + "[" + String(i)
                        + "] = " + String(base0[i]) + " at base 0 is no row position")
                    if base0[i] == -1:
                        none += 1
                    if base1[i] != (base0[i] + 1 if base0[i] >= 0 else base0[i]):  # "no position" stays -1 in every base
                        bad += 1
    except error:
        member_state_free(family, state)
        raise error^
    member_state_free(family, state)
    require(none > 0, "OPTICS.predecessor_ holds the core's none word -1 at base 0")
    require(bad == 0, "index base 1: " + String(bad) + " positions not moved by one (ordering_, predecessor_; as "
        + "stored and I64)")


comptime _LM_V = 260
comptime _LM_D = 8
comptime _LM_CONFIG = ('{"model_type": "llama", "hidden_size": 8, "num_attention_heads": 2, "num_key_value_heads": 2, '
                       '"intermediate_size": 16, "num_hidden_layers": 1, "vocab_size": 260, "rms_norm_eps": 1e-06, '
                       '"max_position_embeddings": 64, "tie_word_embeddings": false}')


def _lm_shape(name: String) -> List[Int]:
    """The llama tensors of the tiny config (checks/native_tests/causal_lm_core_check.mojo `_shape_of`)."""
    if name == "model.embed_tokens.weight" or name == "lm_head.weight":
        return [_LM_V, _LM_D]
    if name.endswith("layernorm.weight") or name == "model.norm.weight":
        return [_LM_D]
    if name.endswith("gate_proj.weight") or name.endswith("up_proj.weight"):
        return [16, _LM_D]
    if name.endswith("down_proj.weight"):
        return [_LM_D, 16]
    return [_LM_D, _LM_D]


def _lm_model() raises -> CausalCoreModel:
    """The tiny in-memory llama model of checks/native_tests/causal_lm_core_check.mojo `_model_with` (its plan the core
    planner's answer for the config; a norm weight 1, every other ((k * 7 + t * 3) % 13 - 6) / 16): the weights a
    CausalLM's load_state_dict gives the member, built in the check (no checkpoint on disk)."""
    var bytes = hf_plan_for(String(_LM_CONFIG))
    var plan = String(StringSlice(unsafe_from_utf8=Span(bytes)))
    var p = causal_plan_view(plan)
    var names = causal_plan_checkpoint_names(p)
    var tensors = Dict[String, CausalTensor]()
    for t in range(len(names)):  # small-loop(the tiny model's twelve tensors)
        var shape = _lm_shape(names[t])
        var n = 1
        for a in range(len(shape)):  # small-loop(a tensor's rank)
            n *= shape[a]
        var data = List[Float32](capacity=n)
        var ones = len(shape) == 1
        for k in range(n):  # small-loop(one tiny tensor's words)
            data.append(Float32(1.0) if ones else Float32(((k * 7 + t * 3) % 13) - 6) / Float32(16.0))
        tensors[names[t]] = CausalTensor(shape^, data^)
    var m = causal_core_build(p, tensors^, String("float32"), False, 0, String(""), String("fp32_v1"), True,
                              List[String](), plan, -1)
    m.model_id = 1
    return m^


def _lm_ids(field: ResultArray) -> List[Int32]:
    """A RESULT field's int32 words."""
    var n = len(field.data) // 4
    var out = List[Int32](capacity=n)
    var src = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(field.data.unsafe_ptr()))
    for k in range(n):  # small-loop(a few ids)
        out.append(src[k])
    return out^


def test_causal_lm_generate_and_stream_ids() raises:
    # lane leftovers-b (verify-forms item 3, coverage round 4: CausalLM.generate / stream were C-smoke-only): the
    # member's own RESULT steps (transformer/causal_member.mojo `lm_causal_generate_ids` / `lm_causal_stream_ids`, the
    # ones mojolearn_estimator_call_named runs for generate and GenerationStream.read) on a tiny model built here.
    # Expectations are the Python class's documented properties: generate keeps the prompt (shape b x (l + wrote)),
    # and a stream read in pieces gives generate's new ids ("Read size does not change sampled ids").
    var m = _lm_model()
    var o = CausalOptions()
    var prompt: List[Int32] = [1, 2, 3]
    var whole = lm_causal_generate_ids(m, prompt.copy(), 1, 3, 4, o)
    require(whole.name == "ids" and whole.dtype == MEMBER_I32, "generate answers an int32 field ids")
    var ids = _lm_ids(whole)
    require(len(ids) == 7, "generate of 4 new ids on a 3-id prompt answers 7 ids, got " + String(len(ids)))
    require(ids[0] == 1 and ids[1] == 2 and ids[2] == 3, "CausalLM.generate: the prompt changed")
    var s = causal_stream_new(m, prompt.copy(), 1, 3, 4, o)
    var read = List[Int32]()
    for _ in range(2):  # small-loop(two reads of two)
        var part = _lm_ids(lm_causal_stream_ids(m, s, 2))
        require(len(part) == 2, "a stream read of 2 answers 2 ids, got " + String(len(part)))
        for k in range(len(part)):  # small-loop(two ids)
            read.append(part[k])
    for k in range(4):  # small-loop(the four new ids)
        require(read[k] == ids[3 + k], "GenerationStream.read id " + String(k) + " is " + String(read[k])
            + ", generate's " + String(ids[3 + k]))


def test_causal_lm_generate_step_logits() raises:
    # task T17 (2026-12-22): CausalLM.generate's output_logits / output_scores (transformer/causal_member.mojo
    # `lm_causal_step_logits`) on the tiny model, judged by the definition of greedy decoding: each new id is the
    # lowest id of largest logit at the position it is chosen from, so the argmax (first of ties) of step t's logits
    # is the id at l + t; the block is (wrote, b, V) step-major
    var m = _lm_model()
    var o = CausalOptions()
    var prompt: List[Int32] = [1, 2, 3]
    var ids = _lm_ids(lm_causal_generate_ids(m, prompt.copy(), 1, 3, 4, o))
    var steps = lm_causal_step_logits(m, ids, 1, 3, 4)
    var v = m.v
    require(len(steps) == 4 * v, "4 generated steps of one row answer 4 x V logits, got " + String(len(steps)))
    for t in range(4):  # small-loop(the four steps)
        var best = 0
        for k in range(1, v):  # small-loop(the tiny vocabulary)
            if steps[t * v + k] > steps[t * v + best]:
                best = k
        require(best == Int(ids[3 + t]), "generate step " + String(t) + ": the argmax of its logits is "
            + String(best) + ", the greedy id is " + String(ids[3 + t]))


def test_index_base_add() raises:
    # rt4 round 2: THE INDEX BASE of a 1-based language's state (core/index_base.mojo `index_base_add`, the C entry's
    # `_add_base`; capi/tests/smoke_index_base.h): positions read at base 1 are base 0's plus one and the none word -1
    # stays -1 (decided item 4, thin6-core; was: becomes 0), int64 and int32 alike (arm
    # capi/sabotage/c_index_base_not_applied.patch adds 0)
    var wide: List[Int64] = [-1, 0, 4]
    var narrow: List[Int32] = [-1, 2, 7]
    index_base_add(Int(wide.unsafe_ptr()), len(wide), MEMBER_I64, 1)
    index_base_add(Int(narrow.unsafe_ptr()), len(narrow), MEMBER_I32, 1)
    require(wide[0] == -1 and wide[1] == 1 and wide[2] == 5, "int64 positions at base 1")
    require(narrow[0] == -1 and narrow[1] == 3 and narrow[2] == 8, "int32 positions at base 1")
    _ = len(wide)  # written through the addresses above
    _ = len(narrow)


def _stream_table(keys: List[String], weights: List[Float64], marked: Bool, mut word: Int) raises -> List[Float64]:
    """LSTMClassifier's class_weight dict `keys` -> `weights` as a STREAMED fit's table (core/member_host_door.mojo
    `_cw_stream_table`, fit(source=)); `marked`: an R named list's dict (SCHEMA_DICT_NAMES). `word`: the option word."""
    ref e = schema_estimator_ref(schema_find(String("LSTMClassifier")))[]
    word = -1
    for j in range(len(e.params)):  # small-loop(the estimator's parameters)
        if e.params[j].name == "class_weight" and e.params[j].pack == SCHEMA_PACK_FIT_OPTION:
            word = e.params[j].index
    require(word >= 0, "LSTMClassifier's class_weight is a fit option")
    var value = SchemaValue(SCHEMA_VALUE_DICT, weights.copy(), 0, keys.copy())
    if marked:
        value.integer = SCHEMA_DICT_NAMES
    var names: List[String] = [String("class_weight")]
    var values = List[SchemaValue]()
    values.append(value^)
    var readv = schema_given(e, names, values)
    var options = List[Float64]()
    _cw_stream_table(e, readv, options)
    return options^


def test_streamed_class_weight_keys_reaching_no_class() raises:
    # lane w80a-r (audit of lane w80-r-adapter, its open doubt): a streamed fit's dict whose keys reach no class index
    # ({'7': 0.25} from Python: a str key names no int class; {"-1": 2} from R) wrote no table, so the member's table
    # check said "holds -1 classes" instead of scikit-learn's absent-key refusal of the in-memory fit. Now the k = 0
    # table [0, stray = every key]: the member (sequence/sequence_member.mojo `_fit_c_source`) then refuses it in
    # scikit-learn's words over the source's classes. An R name spelling 7 still reaches index 7. Fail-proof: put back
    # `if reach == 0: return` in `_cw_stream_table` (the first two tables are then empty)
    var word = -1
    var seven: List[String] = [String("7")]
    var quarter: List[Float64] = [0.25]
    var chosen = _stream_table(seven, quarter, False, word)
    require(len(chosen) == word + 3 and chosen[word + 1] == 0.0 and chosen[word + 2] == 1.0,
            "a Python str key '7' writes the empty table with one stray key")
    var minus: List[String] = [String("-1")]
    var two: List[Float64] = [2.0]
    var below = _stream_table(minus, two, True, word)
    require(len(below) == word + 3 and below[word + 1] == 0.0 and below[word + 2] == 1.0,
            "an R name '-1' indexes no class: the empty table with one stray key")
    var named = _stream_table(seven, quarter, True, word)
    require(len(named) == word + 3 + 8 and named[word + 1] == 8.0 and named[word + 2] == 0.0
            and named[word + 3 + 7] == 0.25 and named[word + 3] != named[word + 3],
            "an R name '7' weighs index 7, the indices before it NaN (no key names them)")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
