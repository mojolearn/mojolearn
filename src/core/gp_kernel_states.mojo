# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The states a Gaussian process kernel made from words is made of (lane w773): its named values, and one state for each
kernel it holds. Its own module because two makers read it that cannot import each other: core/member_state_ops.mojo
(kernel_, clone_with_theta, a clone) and core/archive_load_state.mojo (a model file's kernel), which the former
reaches."""
from core.gp_kernel_params import GP_NOT_A_KERNEL, gp_spec_params
from core.abi.abi_core import MemberCall, member_call, MEMBER_OP_FREE
from core.member_families import MEMBER_FAMILY_GP
from core.member_host_make import member_host_new_words
from core.member_param_tree import tree_nested_of
from core.member_schema_cache import schema_kind_ref
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST
from core.member_state_table import (
    member_state_find, member_state_keep_owned, member_state_mint, member_state_release,
)


def gp_kernel_state_minted(index: Int, var words: List[Float64]) raises -> Int:
    """One kernel state of schema estimator `index` from its canonical words, minted: its handle. The table's refusal
    frees the member state. Once per kernel made from words."""
    var made = member_host_new_words(index, words^)
    var record = MemberSchemaRecord()
    swap(record, made.record)
    try:
        return member_state_mint(made.plan.copy(), made.state, record^)
    except error:
        var free = MemberCall(made.plan.route, made.state)
        try:
            _ = member_call(made.plan.member, MEMBER_OP_FREE, free)
        except:
            pass  # best effort: the first refusal is raised
        raise error^


def gp_kernel_state_free(handle: Int):
    """A minted kernel state no other state holds freed: its member state, then its entry, with the kernels it owns.
    Nothing for 0. Never raises."""
    if handle <= 0:
        return
    try:
        var entry = member_state_find(handle)
        var free = MemberCall(entry[].plan.route, entry[].state)
        try:
            _ = member_call(entry[].plan.member, MEMBER_OP_FREE, free)
        except:
            pass
        member_state_release(handle)
    except:
        pass


def gp_kernel_params_named(root: Int) raises:
    """The named values of the kernel state `root`, read from its words (core/gp_kernel_params.mojo `gp_spec_params`).
    Each kernel it is made of becomes a state of its own, held and owned by the state it belongs to (freed with it:
    core/member_state_table.mojo `member_state_keep_owned`), and is named the same way: scikit-learn's clone.k1 is a
    kernel. An explicit work list, no recursion. Once per kernel made from words, a few words a node."""
    var work: List[Int] = [root]
    while len(work) > 0:  # small-loop(the kernel's nodes)
        var at = work.pop()
        var keys = List[String]()
        var values = List[SchemaValue]()
        var names = List[String]()
        var operands = List[List[Float64]]()
        var listed = gp_spec_params(member_state_find(at)[].record.words, keys, values, names, operands)
        var handles = List[Int64]()
        for k in range(len(operands)):  # small-loop(one operator's operands)
            var words = List[Float64]()
            swap(words, operands[k])
            var index = -1
            _ = schema_kind_ref(MEMBER_FAMILY_GP, Int(words[0]), True, index)
            if index < 0:
                raise Error(GP_NOT_A_KERNEL)
            var child = gp_kernel_state_minted(index, words^)
            try:
                member_state_keep_owned(at, child)
            except error:
                gp_kernel_state_free(child)
                raise error^
            handles.append(Int64(child))
            work.append(child)
            if not listed:
                var one: List[Int64] = [Int64(child)]
                var value = SchemaValue(SCHEMA_VALUE_ESTIMATOR, one^, List[String]())
                value.nested.append(tree_nested_of(Int64(child)))
                keys.append(names[k].copy())
                values.append(value^)
        if listed:
            var value = SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, handles.copy(), List[String]())
            for k in range(len(handles)):  # small-loop(a CompoundKernel's kernels)
                value.nested.append(tree_nested_of(handles[k]))
            keys.append(names[0].copy())
            values.append(value^)
        var entry = member_state_find(at)
        swap(entry[].record.keys, keys)
        swap(entry[].record.values, values)
