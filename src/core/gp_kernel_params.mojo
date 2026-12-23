# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A GAUSSIAN PROCESS KERNEL'S CANONICAL WORDS AND THE PARAMETERS THEY HOLD (lane w773, 2026-12-23; the form of
core/gbdt_names.mojo). The layout's codes, sizes and checks moved here unchanged from gaussian_process/gp_schema.mojo,
which imports them back and says what the words are (its module note, THE KERNEL SPECIFICATIONS).

`gp_spec_params` is the packing read backwards. A kernel the library makes from words (clone_with_theta's answer, a
fitted model's kernel_, a CompoundKernel's kernels) has no named values, so its get_params answered the class's defaults
and its digest hashed them; a Sum, which has no default operand, had no digest at all. core/member_state_ops.mojo
`member_state_mint_words` gives such a state the values read here, scikit-learn's get_params of the kernel it is.

Imports no family module, no member and no kernel. Once per kernel made from words; serial by nature (a few words)."""
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT,
)

#: gaussian_process/checks/kernels.mojo GP_K_* (the member's node kind codes; bindings/mojolearn/_gp_impl.py _K_*)
comptime _GP_K_CONST = 0
comptime _GP_K_WHITE = 1
comptime _GP_K_RBF = 2
comptime _GP_K_MATERN = 3
comptime _GP_K_SUM = 4
comptime _GP_K_PROD = 5
comptime _GP_K_TANIMOTO = 6
comptime _GP_K_MINMAX = 7
#: gaussian_process/gp_leaf_cells.mojo GP_K_* (restated: this file is compiled into the core's front unit, those cells
#: are the kernels')
comptime _GP_K_RATQUAD = 8
comptime _GP_K_EXPSINE = 9
comptime _GP_K_DOT = 10
comptime _GP_K_POW = 11
comptime _GP_K_PAIRWISE = 12
#: The GP family's kernel specification kinds (core/schema/gp_kernels.json; gaussian_process/gp_member.mojo)
comptime GP_SPEC_CONSTANT = 2
comptime GP_SPEC_WHITE = 3
comptime GP_SPEC_RBF = 4
comptime GP_SPEC_MATERN = 5
comptime GP_SPEC_TANIMOTO = 6
comptime GP_SPEC_MINMAX = 7
comptime GP_SPEC_SUM = 8
comptime GP_SPEC_PRODUCT = 9
#: CompoundKernel (lane w708b): a specification that holds whole kernels and is no kernel itself (no estimator fits
#: it, no Sum / Product takes it): `gp_spec_is_kernel` is False for it
comptime GP_SPEC_COMPOUND = 10
#: lane w737
comptime GP_SPEC_RATQUAD = 11
comptime GP_SPEC_EXPSINE = 12
comptime GP_SPEC_DOT = 13
comptime GP_SPEC_PAIRWISE = 14
comptime GP_SPEC_POW = 15
#: a CompoundKernel's canonical words: the kind, the kernel count, then each kernel's word count and canonical words
comptime GP_COMPOUND_HEAD = 2
#: a specification's canonical head: kind, N, S, F, B
comptime GP_SPEC_HEAD = 5
#: the Python door's refusal of an operand that is not one of the connected kernels
#: (bindings/gp_kernel_public_native_door.mojo `_kernel_class_table`)
comptime GP_NOT_A_KERNEL = "TypeError: native GP kernels require a connected built-in kernel without Python subclass protocols"

#: A NODE'S TARGET, its free hyperparameters (gp_member.mojo NEW PARAMETER WORDS): none, its parameter, every entry of
#: its length scales, the first alone, the second alone
comptime GP_TARGET_NONE = 0
comptime GP_TARGET_PARAMETER = 1
comptime GP_TARGET_SCALES = 2
comptime GP_TARGET_FIRST = 3
comptime GP_TARGET_SECOND = 4


def gp_spec_is_kernel(kind: Int) -> Bool:
    """A GP family kind that is a kernel specification (2-9, 11-15)."""
    return gp_spec_is_state(kind) and kind != GP_SPEC_COMPOUND


def gp_spec_is_state(kind: Int) -> Bool:
    """A GP family kind whose state is a specification: a kernel or a CompoundKernel (10)."""
    return kind >= GP_SPEC_CONSTANT and kind <= GP_SPEC_POW


def gp_spec_of_node(code: Int) -> Int:
    """The specification kind whose root is a node of `code` (gaussian_process/checks/kernels.mojo GP_K_*), -1 for a code
    that is no node. The one map: kernel_ and the model files read it."""
    if code >= _GP_K_CONST and code <= _GP_K_MATERN:
        return code + GP_SPEC_CONSTANT
    if code == _GP_K_SUM:
        return GP_SPEC_SUM
    if code == _GP_K_PROD:
        return GP_SPEC_PRODUCT
    if code == _GP_K_TANIMOTO:
        return GP_SPEC_TANIMOTO
    if code == _GP_K_MINMAX:
        return GP_SPEC_MINMAX
    if code == _GP_K_POW:
        return GP_SPEC_POW
    if code == _GP_K_PAIRWISE:
        return GP_SPEC_PAIRWISE
    if code >= _GP_K_RATQUAD and code <= _GP_K_DOT:
        return code - _GP_K_RATQUAD + GP_SPEC_RATQUAD
    return -1


def gp_target_values(target: Int, length: Int) -> Int:
    """How many free values a node of `length` length scales holds under `target`, -1 for no target."""
    if target == GP_TARGET_NONE:
        return 0
    if target == GP_TARGET_SCALES:
        return length
    if target == GP_TARGET_PARAMETER or target == GP_TARGET_FIRST or target == GP_TARGET_SECOND:
        return 1
    return -1


def gp_compound_parts(words: List[Float64]) raises -> List[Int]:
    """Where each kernel of a CompoundKernel's canonical words begins, [first word, word count] per kernel, each
    checked as a kernel's (`gp_spec_counts`). Refused in words otherwise."""
    if len(words) < GP_COMPOUND_HEAD or Int(words[0]) != GP_SPEC_COMPOUND:
        raise Error(GP_NOT_A_KERNEL)
    var kernels = Int(words[1])
    if kernels < 1:
        raise Error("ValueError: CompoundKernel: kernels must hold at least one kernel")
    var parts = List[Int]()
    var at = GP_COMPOUND_HEAD
    for _ in range(kernels):  # small-loop(the compound's kernels)
        if at >= len(words):
            raise Error(GP_NOT_A_KERNEL)
        var count = Int(words[at])
        _ = gp_spec_counts(words, at + 1, count)
        parts.append(at + 1)
        parts.append(count)
        at += 1 + count
    if at != len(words):
        raise Error(GP_NOT_A_KERNEL)
    return parts^


def gp_spec_counts(words: List[Float64], at: Int, count: Int) raises -> Tuple[Int, Int, Int, Int]:
    """(N, S, F, B) of the canonical specification words `words[at : at + count]`, checked: a kernel kind, N >= 1,
    and the word count GP_SPEC_HEAD + 4 N + S + B. Anything else is not a kernel specification: refused in the
    door's words for an operand that is not a connected kernel."""
    if count < GP_SPEC_HEAD or at + count > len(words) or not gp_spec_is_kernel(Int(words[at])):
        raise Error(GP_NOT_A_KERNEL)
    var n = Int(words[at + 1])
    var s = Int(words[at + 2])
    var f = Int(words[at + 3])
    var b = Int(words[at + 4])
    if n < 1 or s < 0 or f < 0 or b < 0 or count != GP_SPEC_HEAD + 4 * n + s + b:
        raise Error(GP_NOT_A_KERNEL)
    return (n, s, f, b)


# ---------------------------------------------------------------- the parameters


def _metric_name(code: Int) raises -> String:
    """A PairwiseKernel's metric of its code (core/schema/gp_kernels.json `metric` spellings; 1 is 'poly' and
    'polynomial', one kernel)."""
    var names: List[String] = [String("linear"), String("poly"), String("rbf"), String("sigmoid"), String("laplacian"),
                               String("cosine"), String("chi2"), String("additive_chi2")]
    if code < 0 or code >= len(names):
        raise Error(GP_NOT_A_KERNEL)
    return names[code].copy()


def _number(x: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, x, String(""))


def _bounds(words: List[Float64], at: Int, count: Int) -> SchemaValue:
    """A `*_bounds` value of `count` free values whose (low, high) pairs begin at `words[at]`: "fixed" for none, one
    pair when every value has the same, else one row a value."""
    if count < 1:
        return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("fixed"))
    var same = True
    for i in range(1, count):  # small-loop(a kernel's length scales)
        same = same and words[at + 2 * i] == words[at] and words[at + 2 * i + 1] == words[at + 1]
    var pairs = List[Float64](capacity=2 * count)
    for i in range(2 if same else 2 * count):  # small-loop(two words a free value)
        pairs.append(words[at + i])
    if same:
        return SchemaValue(pairs^)
    return SchemaValue(SCHEMA_VALUE_ARRAY, pairs^, 2, List[String]())


def _words_of(words: List[Float64], first: Int, count: Int) -> List[Float64]:
    var part = List[Float64](capacity=count)
    for i in range(count):  # small-loop(one kernel's words)
        part.append(words[first + i])
    return part^


def _operand_first(words: List[Float64], last: Int) -> Int:
    """The first node of the operand whose root is node `last` of a postfix table (an operator owes two operands, a power
    one, a leaf none)."""
    var owed = 1
    var i = last
    while i > 0:  # small-loop(the kernel's nodes)
        var code = Int(words[GP_SPEC_HEAD + i])
        if code == _GP_K_SUM or code == _GP_K_PROD:
            owed += 1
        elif code != _GP_K_POW:
            owed -= 1
        if owed == 0:
            break
        i -= 1
    return i


def _operand(words: List[Float64], n: Int, s: Int, first: Int, end: Int) -> List[Float64]:
    """The canonical words of the kernel that nodes [first, end) of an N-node, S-scale table are."""
    var lengths = GP_SPEC_HEAD + 2 * n
    var scales = GP_SPEC_HEAD + 3 * n
    var targets = scales + s
    var scales_before = 0
    var scales_own = 0
    var free_before = 0
    var free_own = 0
    for i in range(end):  # small-loop(the kernel's nodes)
        var length = Int(words[lengths + i])
        var free = gp_target_values(Int(words[targets + i]), length)
        if i < first:
            scales_before += length
            free_before += free
        else:
            scales_own += length
            free_own += free
    var nodes = end - first
    var part = List[Float64](capacity=GP_SPEC_HEAD + 4 * nodes + scales_own + 2 * free_own)
    part.append(Float64(gp_spec_of_node(Int(words[GP_SPEC_HEAD + end - 1]))))
    part.append(Float64(nodes))
    part.append(Float64(scales_own))
    part.append(Float64(free_own))
    part.append(Float64(2 * free_own))
    for section in range(3):  # small-loop(the kinds, the parameters, the lengths)
        for i in range(first, end):  # small-loop(the operand's nodes)
            part.append(words[GP_SPEC_HEAD + section * n + i])
    for i in range(scales_own):  # small-loop(the operand's length scales)
        part.append(words[scales + scales_before + i])
    for i in range(first, end):  # small-loop(the operand's targets)
        part.append(words[targets + i])
    for i in range(2 * free_own):  # small-loop(the operand's bounds)
        part.append(words[targets + n + 2 * free_before + i])
    return part^


def _leaf_params(words: List[Float64], s: Int, mut keys: List[String], mut values: List[SchemaValue]) raises:
    """The parameters of a kernel of one node (gp_schema.mojo A LEAF, A TABLE LEAF)."""
    var code = Int(words[GP_SPEC_HEAD])
    var parameter = words[GP_SPEC_HEAD + 1]
    var scales = GP_SPEC_HEAD + 3
    var target = Int(words[scales + s])
    var bounds = scales + s + 1
    if code == _GP_K_RBF or code == _GP_K_MATERN:
        keys.append(String("length_scale"))
        if s == 1:
            values.append(_number(words[scales]))
        else:
            values.append(SchemaValue(_words_of(words, scales, s)))
        if code == _GP_K_MATERN:
            keys.append(String("nu"))
            values.append(_number(parameter))
        keys.append(String("length_scale_bounds"))
        values.append(_bounds(words, bounds, s if target == GP_TARGET_SCALES else 0))
        return
    # one hyperparameter, or two in theta's order; the first is the node's parameter where the node has no scale
    var first = String("variance")  # TanimotoKernel, MinMaxKernel
    var second = String("")
    if code == _GP_K_CONST:
        first = String("constant_value")
    elif code == _GP_K_WHITE:
        first = String("noise_level")
    elif code == _GP_K_RATQUAD:
        first = String("alpha")
        second = String("length_scale")
    elif code == _GP_K_EXPSINE:
        first = String("length_scale")
        second = String("periodicity")
    elif code == _GP_K_DOT:
        first = String("sigma_0")
    elif code == _GP_K_PAIRWISE:
        first = String("gamma")
    var first_free = 0
    if target == GP_TARGET_PARAMETER or target == GP_TARGET_SCALES or target == GP_TARGET_FIRST:
        first_free = 1
    keys.append(first.copy())
    values.append(_number(words[scales] if s > 0 else parameter))
    keys.append(first + "_bounds")
    values.append(_bounds(words, bounds, first_free))
    if second.byte_length() > 0:
        keys.append(second.copy())
        values.append(_number(words[scales + 1]))
        keys.append(second + "_bounds")
        values.append(_bounds(words, bounds + 2 * first_free,
                              1 if target == GP_TARGET_SCALES or target == GP_TARGET_SECOND else 0))
    if code == _GP_K_PAIRWISE:
        keys.append(String("metric"))
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, _metric_name(Int(parameter))))
        if words[scales + 1] != 1.0 or words[scales + 2] != 3.0:
            # pairwise_kernels_kwargs, None for scikit-learn's own coef0 and degree
            var names: List[String] = [String("coef0"), String("degree")]
            keys.append(String("pairwise_kernels_kwargs"))
            values.append(SchemaValue(SCHEMA_VALUE_DICT, _words_of(words, scales + 1, 2), 0, names^))


def gp_spec_params(words: List[Float64], mut keys: List[String], mut values: List[SchemaValue], mut names: List[String],
                   mut operands: List[List[Float64]]) raises -> Bool:
    """The constructor's parameters of the kernel whose canonical words are `words` (gp_schema.mojo `_pair_finish`,
    `_power_finish`, `_table_finish` and the leaves, read backwards; packing the answer again gives the words). Its
    numbers, texts and bounds go to `keys` and `values`; each kernel it is made of to `operands`, canonical words again,
    with the parameter it is in `names`. True for a CompoundKernel, whose operands are together the one list `kernels`."""
    if len(words) > 0 and Int(words[0]) == GP_SPEC_COMPOUND:
        var parts = gp_compound_parts(words)
        for k in range(len(parts) // 2):  # small-loop(the compound's kernels)
            names.append(String("kernels"))
            operands.append(_words_of(words, parts[2 * k], parts[2 * k + 1]))
        return True
    var counts = gp_spec_counts(words, 0, len(words))
    var n = counts[0]
    var s = counts[1]
    var root = Int(words[GP_SPEC_HEAD + n - 1])
    if root == _GP_K_SUM or root == _GP_K_PROD:
        var second = _operand_first(words, n - 2)
        names.append(String("k1"))
        operands.append(_operand(words, n, s, 0, second))
        names.append(String("k2"))
        operands.append(_operand(words, n, s, second, n - 1))
    elif root == _GP_K_POW:
        names.append(String("kernel"))
        operands.append(_operand(words, n, s, 0, n - 1))
        keys.append(String("exponent"))
        values.append(_number(words[GP_SPEC_HEAD + 2 * n - 1]))
    else:
        _leaf_params(words, s, keys, values)
    return False
