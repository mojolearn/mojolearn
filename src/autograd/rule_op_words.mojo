# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF TWO SESSION OPERATIONS THAT A DERIVATIVE RULE WRITES (lane w1110, 2026-12-30; AGENTS.md "Where a body
lives"): the code and the kinds of the row adjoint (autograd/row_adjoint.mojo: softmax's, log_softmax's and logsumexp's
one derivative node) and of the wide operation (autograd/wide.mojo: a rule's steps in float64). Moved here unchanged from
those two modules, which import them back, so that the expression differentiator (autograd/function_rules_expr.mojo), the
estimators' kit and the rules that write such a node compile these numbers and not the tape the two modules run on. A
rule's unit therefore holds no line of autograd/tape.mojo for their sake.

No function, no state: numbers a program's node carries. Unsafe memory operations: none."""

#: the row adjoint's session code, and which function's derivative the node is (its first word)
comptime OPS_ROW_ADJOINT = 312
comptime ROW_ADJOINT_SOFTMAX = 1
comptime ROW_ADJOINT_LOG_SOFTMAX = 2
comptime ROW_ADJOINT_LOGSUMEXP = 3

#: the wide operation's session code, and what the node does (its first word)
comptime OPS_WIDE = 314
comptime WIDE_WIDEN = 0
comptime WIDE_NARROW = 1
comptime WIDE_CONST = 2
comptime WIDE_BINARY = 3
comptime WIDE_UNARY = 4
comptime WIDE_WHERE = 5
comptime WIDE_FIELD = 6
#: lane w1456 (autograd/wide.mojo `_wide_layout`): the kinds that move wide values and add them along an axis, which a rule
#: whose whole program is float64 writes (autograd/function_rule_kit.mojo `RuleProgram.wide`)
comptime WIDE_VIEW = 7
comptime WIDE_TAKE = 8
comptime WIDE_JOIN = 9
comptime WIDE_SUM = 10
#: lane w1463 (audit w1457a): the matrix product of wide values as ONE operation (autograd/wide.mojo `_wide_layout`): no
#: table of M x K x N products is made
comptime WIDE_MATMUL = 11
#: WIDE_BINARY's operations (ints[1]); a comparison's kind is ints[2]
comptime WIDE_ADD = 0
comptime WIDE_SUB = 1
comptime WIDE_MUL = 2
comptime WIDE_DIV = 3
comptime WIDE_POW = 4
comptime WIDE_COMPARE = 5
#: WIDE_UNARY's operations (ints[1])
comptime WIDE_EXP = 0
comptime WIDE_LOG = 1
comptime WIDE_SQRT = 2
comptime WIDE_ABS = 3
comptime WIDE_SIGN = 4
comptime WIDE_FLOOR = 5
#: lane w1478: the sine, the cosine and the hyperbolic tangent in float64, by the functions a float64 program's own
#: evaluator computes them with (usermodel/arith.mojo `usin`, `ucos`, `utanh` over the 64-bit word: no second body), so
#: that a statement of a float64 call that holds one has its derivative rule (autograd/function_rule_state.mojo THE
#: FLOAT64 WIDTH)
comptime WIDE_SIN = 6
comptime WIDE_COS = 7
comptime WIDE_TANH = 8
