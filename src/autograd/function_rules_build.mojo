# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HOW A DERIVATIVE RULE WRITES ITS PROGRAMS (moved out of autograd/function_rules.mojo, unchanged, by lane w881 so that a
family's rule module and the table that calls it share one body): nodes, inputs and outputs appended to an OpsProgram
of session operations. Once per rule bound. No state."""
from autograd.program import OpsProgram, PROGRAM_IN_FLOAT, PROGRAM_IN_IDS
from autograd.rankn import ShapeN


def rule_node(mut p: OpsProgram, code: Int, args: List[Int], ints: List[Int], fs: List[Float32]) -> Int:
    """One more node of `p` over the values `args` (an input or an earlier node each); its value ref."""
    p.code.append(code)
    for k in range(len(args)):  # small-loop(a node's operands)
        p.args.append(args[k])
    for k in range(len(ints)):  # small-loop(a node's integer arguments: description words)
        p.ints.append(ints[k])
    for k in range(len(fs)):  # small-loop(a node's float arguments: description words)
        p.fs.append(fs[k])
    p.end_node()
    return p.n_in + p.n_nodes() - 1


def rule_unary(mut p: OpsProgram, code: Int, a0: Int, ints: List[Int]) -> Int:
    var args: List[Int] = [a0]
    return rule_node(p, code, args, ints, List[Float32]())


def rule_binary(mut p: OpsProgram, code: Int, a0: Int, a1: Int) -> Int:
    var args: List[Int] = [a0, a1]
    return rule_node(p, code, args, List[Int](), List[Float32]())


def rule_scale(mut p: OpsProgram, a0: Int, factor: Float32) -> Int:
    """factor times a0 (autograd/ops_api.mojo OPS_SCALE)."""
    var args: List[Int] = [a0]
    var fs: List[Float32] = [factor]
    return rule_node(p, 12, args, List[Int](), fs)


def rule_input(mut p: OpsProgram, shape: ShapeN, ids: Bool):
    p.n_in += 1
    p.in_shapes.append(shape)
    p.in_kinds.append(PROGRAM_IN_IDS if ids else PROGRAM_IN_FLOAT)


def rule_output(mut p: OpsProgram, at: Int, shape: ShapeN):
    p.outs.append(at)
    p.out_shapes.append(shape)
