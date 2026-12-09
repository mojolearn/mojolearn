# SPDX-License-Identifier: Apache-2.0
"""THE LANGUAGE-MODEL FAMILY UNIT of the split C library (lane split-build, 2026-12-08; core/split_unit.mojo; the form
of capi/split/unit_neural.mojo): LmTokenizer (lm1), LmByte (lm2), LmCausal (lm3), and the lm_corpus, byte_lm and HF
models' function tables. core/member_route_resolve.mojo's and core/function_route_rows.mojo's statements for them.
Exports `mjunit_language_v1` only."""
from core.native_descriptor_abi import NativeDescriptorError
from core.member_abi import MemberPlan
from core.member_families import member_family_name
from core.split_unit import (
    SPLIT_OP_HELLO, SPLIT_OP_REFUSAL, SPLIT_OP_ROUTE, SPLIT_OP_NEW_KIND, SPLIT_OP_WORDS, SPLIT_OP_FN_ROUTE,
    split_int, split_unit_hello, split_put_text, split_put_plan, split_put_function_route, split_put_result,
    split_unit_fail, split_with_kind, split_table_at, split_not_here,
)
from core.split_unit_map import SPLIT_UNIT_LANGUAGE
from core.member_route_rows_lm1 import lm1_route_serves, lm1_route, lm1_route_refusal
from core.member_route_rows_lm2 import lm2_route_serves, lm2_route, lm2_route_refusal
from core.member_route_rows_lm3 import lm3_route_serves, lm3_route, lm3_route_refusal
from core.function_rows_lm1 import fn_lm1_route_serves, fn_lm1_route
from core.function_rows_lm2b import fn_lm2b_route_serves, fn_lm2b_route
from core.function_rows_lm3 import fn_lm3_route_serves, fn_lm3_route
# the front's calls into this unit (core/seam_language.mojo, core/seam_lm_tok.mojo: SPLIT_OP_SEAM), answered with the
# direct calls those modules make in the single library
from core.device_route import DeviceRoute
from core.split_unit import (
    SPLIT_OP_SEAM, SEAM_TOK_STATE_MINT, SEAM_BYTE_LM_MODEL_SAVE, SEAM_BYTE_LM_FROM_CHECKPOINT, SEAM_BYTE_LM_DIGEST,
    SEAM_SCHEMA_HOOK, SEAM_VERIFY_GENERATION, SEAM_VERIFY_CAUSAL_LM,
)
from core.verify_lm_capture import verify_generation, verify_causal_lm
from core.split_hooks_language import split_hooks_answer  # generated into the split stage by tools/ops/capi_split.py
from tokenizer.corpus_entry import tok_state_mint
from training.byte_lm_member import byte_lm_model_save, byte_lm_trainer_from_checkpoint_bytes, byte_lm_member_digest


def _seam(aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    """One front call (core/split_unit.mojo SPLIT_OP_SEAM): the seam id, then its words and addresses."""
    var seam = split_int(pp, np, 0)
    if seam == SEAM_SCHEMA_HOOK:
        split_hooks_answer(aa, na, pp, np)  # this unit's param hooks (generated: core/split_hooks_language.mojo)
    elif seam == SEAM_TOK_STATE_MINT:
        split_put_result(result, tok_state_mint(split_int(pp, np, 1), split_int(pp, np, 2)))
    elif seam == SEAM_BYTE_LM_MODEL_SAVE:
        MutPointer[List[UInt8], MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = (
            byte_lm_model_save(split_int(pp, np, 1)))
    elif seam == SEAM_BYTE_LM_FROM_CHECKPOINT:
        var route = MutPointer[DeviceRoute, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        split_put_result(result, byte_lm_trainer_from_checkpoint_bytes(split_int(pp, np, 1), split_int(pp, np, 2),
            split_int(pp, np, 3), route[]))
    elif seam == SEAM_VERIFY_GENERATION:
        var device = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var out_path = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        var expect_path = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
        MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))[] = verify_generation(
            device[], out_path[], expect_path[])
    elif seam == SEAM_VERIFY_CAUSAL_LM:
        var device = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
        var formats = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 1))
        var out_path = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 2))
        var left = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 3))
        var right = MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 4))
        MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 5))[] = verify_causal_lm(
            device[], formats[], out_path[], left[], right[])
    elif seam == SEAM_BYTE_LM_DIGEST:
        MutPointer[String, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = (
            byte_lm_member_digest(split_int(pp, np, 1), split_int(pp, np, 2) != 0))
    else:
        raise split_not_here("language", "seam " + String(seam))


def _refusal(family: Int, device: Int, mode: Int, vendor: Int) -> String:
    if lm1_route_serves(family):
        return lm1_route_refusal(family, device, mode, vendor)
    if lm2_route_serves(family):
        return lm2_route_refusal(family, device, mode, vendor)
    if lm3_route_serves(family):
        return lm3_route_refusal(family, device, mode, vendor)
    return String("")


def _route(family: Int, kind: Int, device: Int, mode: Int, vendor: Int) raises -> MemberPlan:
    if lm1_route_serves(family):
        return split_with_kind(lm1_route(family, device, mode, vendor), kind)
    if lm2_route_serves(family):
        return split_with_kind(lm2_route(family, device, mode, vendor), kind)
    if lm3_route_serves(family):
        return split_with_kind(lm3_route(family, device, mode, vendor), kind)
    raise split_not_here("language", "the " + member_family_name(family) + " member family")


def _function_route(table_at: Int, route_at: Int) raises:
    var table = split_table_at(table_at)
    if fn_lm1_route_serves(table[]):
        split_put_function_route(route_at, fn_lm1_route(table[]))
    elif fn_lm3_route_serves(table[]):
        split_put_function_route(route_at, fn_lm3_route(table[]))
    elif fn_lm2b_route_serves(table[]):
        split_put_function_route(route_at, fn_lm2b_route(table[]))
    else:
        raise split_not_here("language", "the function entry table '" + table[] + "'")


def _answer(operation: Int, aa: Int, na: Int, pp: Int, np: Int, result: Int) raises:
    if operation == SPLIT_OP_HELLO:
        split_unit_hello(SPLIT_UNIT_LANGUAGE, aa, na)
    elif operation == SPLIT_OP_REFUSAL:
        split_put_text(split_int(aa, na, 0), _refusal(split_int(pp, np, 0), split_int(pp, np, 2),
            split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_ROUTE:
        split_put_plan(split_int(aa, na, 0), _route(split_int(pp, np, 0), split_int(pp, np, 1),
            split_int(pp, np, 2), split_int(pp, np, 3), split_int(pp, np, 4)))
    elif operation == SPLIT_OP_NEW_KIND:
        split_put_result(result, -1)
    elif operation == SPLIT_OP_WORDS:
        pass
    elif operation == SPLIT_OP_FN_ROUTE:
        _function_route(split_int(aa, na, 0), split_int(aa, na, 1))
        split_put_result(result, 1)
    elif operation == SPLIT_OP_SEAM:
        _seam(aa, na, pp, np, result)
    else:
        raise split_not_here("language", "operation " + String(operation))


@export
def mjunit_language_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                       context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        _answer(operation, aa, na, pp, np, result)
        return 0
    except problem:
        return split_unit_fail(problem, context, sink)
