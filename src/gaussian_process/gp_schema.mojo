# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GAUSSIAN PROCESS SCHEMA'S FINISHES AND HOOK (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md
C16, C18 and the FILE FIX row "kernel_table"; the kernel specifications: lane M-GP, pass 3, C_LIBRARY_PASS3_SPEC.md 5.1
"SPEC values").

THE ESTIMATORS' FINISH (`gp_schema_finish`, GaussianProcessRegressor kind 0 / GaussianProcessClassifier kind 1): the
kernel's postfix table written after the header words (gaussian_process/gp_member.mojo NEW PARAMETER WORDS: 8 N, 9 S,
10 F, 11 B; then kinds[N], parameters[N], lengths[N], scales[S], targets[N], bounds[B]).
  * kernel=None: the door's default (bindings/gp_regressor_native_door.mojo `_gpr_default_kernel`:
    `ConstantKernel(1.0, "fixed") * RBF(1.0, "fixed")`; the classifier's default is the same product): N = 3, S = 1,
    F = 0, B = 0; kinds [CONST, RBF, PROD], parameters [1.0, 0.0, 0.0], lengths [0, 1, 0], scales [1.0], targets
    [0, 0, 0].
  * kernel=<a kernel specification's state handle> (gp.json `kernel`: an ESTIMATOR of role spec, packed
    {"count_tail": 7}: word 7 the specification's word count, its words after the header): the specification's own
    canonical table (below) moved into place, as the door's `gpr_member_words` packs a kernel object's
    (bindings/gpr_member_public_door.mojo:111-169: `gp_kernel_arrays` + `gp_free`), the free values and bounds with it:
    either estimator's optimizer and log_marginal_likelihood(theta) move them, and `kernel_` names them.
  Word 3 (optimize) is the optimizer's code AND a free hyperparameter (the door's `optimizer is not None and
  len(free.values) > 0`): 0 when F is 0. Word 7 is then the regressor's n_targets (0 None; lane w708), 0 for the
  classifier.

THE KERNEL SPECIFICATIONS (core/schema/gp_kernels.json, the GP family's kinds 2-9: ConstantKernel, WhiteKernel, RBF,
Matern, TanimotoKernel, MinMaxKernel, Sum, Product; role "spec": made by name, never fitted, passed as an ESTIMATOR
value). Their CANONICAL WORDS, the NEW words their state keeps (GP_SPEC_HEAD + the table):
  0 the kind (2-9), 1 N, 2 S, 3 F, 4 B, then kinds[N], parameters[N], lengths[N], scales[S], targets[N], bounds[B]
  (float64 as given: the member rounds parameters, scales and bounds to float32 at the GP's NEW, as the door's
  `GPKernelStorage` / `gp_free` do).
  `gp_kernel_schema_finish` builds them from the packed parameters:
  * a LEAF (kinds 2-7; raw words: 0 kind, 1 the scalar parameter (constant_value, noise_level, variance, Matern's nu;
    RBF none), 2 the length-scale count (count_tail; RBF, Matern), 3 bounds "fixed" (1), 4 the bound word count (the
    hook), 5 unused; then the length scales, then the bounds): one node, the door's `_nodes()` / `_hyper()`
    (bindings/mojolearn/_gp_impl.py: (kind, param, length_scales); free values the length scales or the one
    parameter, each with its (low, high) pair, none when "fixed").
  * a PAIR (kinds 8 Sum, 9 Product; raw words: 0 kind, 1 k1's word count, 2 k2's (count_tail), then k1's canonical
    words, then k2's): `_Combined._nodes()` = k1's nodes + k2's nodes + the operator node (SUM 4 / PROD 5, parameter
    0, no length scale, fixed), its free values and bounds k1's then k2's.
  * a COMPOUND (kind 10 CompoundKernel, lane w708b: scikit-learn's kernel_ of a classifier of more than two classes):
    0 the kind, 1 the kernel count, then each kernel's word count and canonical words (`gp_compound_parts`), as the
    reader packs a list of specifications ({"count_tail": 1}). It holds kernels and is none: no estimator or pair
    takes it.
  * a TABLE LEAF (kinds 11 RationalQuadratic, 12 ExpSineSquared, 13 DotProduct, 14 PairwiseKernel; lane w737): one node
    whose hyperparameters are ALL length-scale entries (gaussian_process/gp_leaf_cells.mojo A LEAF), in theta's order:
    [alpha, length_scale], [length_scale, periodicity], [sigma_0], [gamma, coef0, degree] (coef0 and degree are
    settings, never free). Its parameter is a PairwiseKernel's metric code, else 0. TARGET 2 every entry free, 3 the
    first alone, 4 the second alone. Raw words: 0 kind, 1 and 2 the two hyperparameters (2: a PairwiseKernel's metric),
    3 .. 5 the first's bounds as ["fixed" (1), low, high], 6 .. 8 the second's (6, 7: a PairwiseKernel's coef0, degree).
  * a POWER (kind 15 Exponentiation): raw words 0 kind, 1 the exponent, 2 the operand's word count, then its canonical
    words; its nodes, then the node POW whose parameter is the exponent, fixed.
  `gp_kernel_bounds_hook` reads a leaf's `*_bounds` value as the door's `_kernel_bounds_input`
  (bindings/gp_kernel_public_native_door.mojo:376-393): "fixed", one pair for every hyperparameter, or one pair per
  hyperparameter (an ARRAY of rows x 2), each finite and positive with low <= high, in the door's words; the pairs
  expanded (one per hyperparameter) after the length scales.

Python-free; once per construction. Serial by nature.
"""
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NUMBERS
from core.member_schema_types import SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT
from core.member_schema_types import SCHEMA_VALUE_NONE
from core.member_lent import lent_len  # lane LENT: another param's lent view is counted, not read as `numbers`
from core.member_schema_text import schema_param_index, schema_hook_refuse, schema_repr_text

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
#: gaussian_process/gp_member.mojo `_HEADER`
comptime GP_SCHEMA_HEADER = 12
#: the estimators' word that counts a kernel specification's words packed after the header (gp.json `kernel`
#: {"count_tail": 7}; the member's reserved word 7)
comptime GP_SCHEMA_KERNEL_COUNT = 7
#: the regressor's n_targets as the schema packs it (gp.json {"word": 11}; 0 None): the finish moves it to word 7, which
#: the kernel's count leaves, and writes the bound words' count here (lane w708)
comptime GP_SCHEMA_PRIOR_TARGETS = 11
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
#: a table leaf's raw words (gp_kernels.json "words": 9) and their places
comptime _TABLE_WORDS = 9
comptime _TABLE_FIRST = 3
comptime _TABLE_SECOND = 6
#: its canonical words: the kind, the kernel count, then each kernel's word count and canonical words
comptime GP_COMPOUND_HEAD = 2
#: a specification's canonical head: kind, N, S, F, B
comptime GP_SPEC_HEAD = 5
#: a leaf's raw words (gp_kernels.json "words": 6) and their places
comptime _LEAF_WORDS = 6
comptime _LEAF_VALUE = 1
comptime _LEAF_SCALES = 2
comptime _LEAF_FIXED = 3
comptime _LEAF_BOUNDS = 4
#: a pair's raw words (gp_kernels.json "words": 3)
comptime _PAIR_WORDS = 3
#: the Python door's refusal of an operand that is not one of the connected kernels
#: (bindings/gp_kernel_public_native_door.mojo `_kernel_class_table`)
comptime GP_NOT_A_KERNEL = "TypeError: native GP kernels require a connected built-in kernel without Python subclass protocols"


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


#: A NODE'S TARGET, its free hyperparameters (gp_member.mojo NEW PARAMETER WORDS): none, its parameter, every entry of
#: its length scales, the first alone, the second alone
comptime GP_TARGET_NONE = 0
comptime GP_TARGET_PARAMETER = 1
comptime GP_TARGET_SCALES = 2
comptime GP_TARGET_FIRST = 3
comptime GP_TARGET_SECOND = 4


def gp_target_values(target: Int, length: Int) -> Int:
    """How many free values a node of `length` length scales holds under `target`, -1 for no target."""
    if target == GP_TARGET_NONE:
        return 0
    if target == GP_TARGET_SCALES:
        return length
    if target == GP_TARGET_PARAMETER or target == GP_TARGET_FIRST or target == GP_TARGET_SECOND:
        return 1
    return -1


def gp_kernel_table_malformed(kinds: List[Int], params: List[Float64], lengths: List[Int], scales: List[Float64],
                              targets: List[Int]) -> Bool:
    """A saved kernel's node table that no kernel's construction writes: a code that is no node, an operator without its
    operands or with more than one kernel left, a leaf of another number of values, a target it does not have, a value
    that is no hyperparameter. Once per load."""
    var depth = 0
    var at = 0
    for i in range(len(kinds)):  # small-loop(the kernel's nodes)
        var code = kinds[i]
        var length = lengths[i]
        var target = targets[i]
        if gp_spec_of_node(code) < 0 or gp_target_values(target, length) < 0 or length < 0 or at + length > len(scales):
            return True
        if code == _GP_K_SUM or code == _GP_K_PROD:
            depth -= 1
        elif code != _GP_K_POW:
            depth += 1
        if depth < 1:
            return True
        var wanted = 0
        if code == _GP_K_RATQUAD or code == _GP_K_EXPSINE:
            wanted = 2
        elif code == _GP_K_DOT:
            wanted = 1
        elif code == _GP_K_PAIRWISE:
            wanted = 3
        var scaled = code == _GP_K_RBF or code == _GP_K_MATERN
        if (scaled and length < 1) or (not scaled and length != wanted):
            return True
        var joins = code == _GP_K_SUM or code == _GP_K_PROD or code == _GP_K_POW
        if (joins and target != GP_TARGET_NONE) or (target == GP_TARGET_PARAMETER and (scaled or wanted > 0)) or (
                target == GP_TARGET_SCALES and (not scaled and wanted != 1 and wanted != 2)) or (
                target == GP_TARGET_FIRST and wanted < 2) or (target == GP_TARGET_SECOND and wanted != 2):
            return True
        for j in range(length):  # small-loop(the node's length scales)
            var value = scales[at + j]
            # a PairwiseKernel's settings are any finite numbers, sigma_0 may be 0, every other scale is positive
            if value - value != 0.0 or (code != _GP_K_PAIRWISE and (value < 0.0 or (value == 0.0 and code != _GP_K_DOT))):
                return True
        at += length
        var value = params[i]
        if code == _GP_K_MATERN:
            if not (value > 0.0):  # nu: any positive number, infinity included
                return True
        elif value - value != 0.0 or (code == _GP_K_PAIRWISE and not (value >= 0.0 and value <= 7.0
                                                                      and value == Float64(Int(value)))):
            return True
    return depth != 1


def gp_spec_hyper_json(words: List[Float64], at: Int, count: Int, mut text: String) raises:
    """scikit-learn's `kernel.hyperparameters` of the kernel whose canonical words are `words[at : at + count]`: one JSON
    object {"name", "value_type", "bounds", "n_elements", "fixed"} each, in the kernel's order (a pair's k1 then k2,
    `k1__` and `k2__` before their names, `kernel__` under an Exponentiation; a leaf's by name), the fixed ones too with
    the bounds "fixed", appended to `text` with commas between. Once per read of the attribute."""
    var counts = gp_spec_counts(words, at, count)
    var n = counts[0]
    var kinds = at + GP_SPEC_HEAD
    var lengths = kinds + 2 * n
    var targets = kinds + 3 * n + counts[1]
    # each node's prefix, from the root down: of a postfix table read backwards a node comes before its operands, the
    # second operand first
    var prefixes = List[String](length=n, fill=String(""))
    var owed: List[String] = [String("")]
    for i in range(n - 1, -1, -1):  # small-loop(the kernel's nodes)
        var own = owed.pop()
        var code = Int(words[kinds + i])
        if code == _GP_K_SUM or code == _GP_K_PROD:
            owed.append(own + "k1__")
            owed.append(own + "k2__")
        elif code == _GP_K_POW:
            owed.append(own + "kernel__")
        prefixes[i] = own^
    var bound = targets + n
    for i in range(n):  # small-loop(the kernel's nodes)
        var code = Int(words[kinds + i])
        var target = Int(words[targets + i])
        var names: List[String] = [String("length_scale")]
        var elements = 1
        if code == _GP_K_SUM or code == _GP_K_PROD or code == _GP_K_POW:
            continue
        elif code == _GP_K_CONST:
            names[0] = "constant_value"
        elif code == _GP_K_WHITE:
            names[0] = "noise_level"
        elif code == _GP_K_TANIMOTO or code == _GP_K_MINMAX:
            names[0] = "variance"
        elif code == _GP_K_DOT:
            names[0] = "sigma_0"
        elif code == _GP_K_PAIRWISE:
            names[0] = "gamma"
        elif code == _GP_K_RATQUAD:
            names = [String("alpha"), String("length_scale")]
        elif code == _GP_K_EXPSINE:
            names = [String("length_scale"), String("periodicity")]
        else:
            elements = Int(words[lengths + i])  # an RBF's or a Matern's length scales
        for k in range(len(names)):  # small-loop(a leaf's one or two hyperparameters)
            var free = target == GP_TARGET_PARAMETER or target == GP_TARGET_SCALES or target == GP_TARGET_FIRST + k
            if text.byte_length() > 1:
                text += ", "
            text += '{"name": "' + prefixes[i] + names[k] + '", "value_type": "numeric", "bounds": '
            if free:
                for e in range(elements):  # small-loop(one pair a value)
                    text += "[[" if e == 0 else ", ["
                    text += String(words[bound]) + ", " + String(words[bound + 1]) + "]"
                    bound += 2
                text += "]"
            else:
                text += '"fixed"'
            text += ', "n_elements": ' + String(elements) + ', "fixed": ' + ("false" if free else "true") + "}"


def gp_spec_reads_vectors(words: List[Float64], at: Int, count: Int) raises -> Bool:
    """scikit-learn's `kernel.requires_vector_input`: a leaf other than a ConstantKernel or a WhiteKernel."""
    var n = gp_spec_counts(words, at, count)[0]
    for i in range(n):  # small-loop(the kernel's nodes)
        var code = Int(words[at + GP_SPEC_HEAD + i])
        if code != _GP_K_CONST and code != _GP_K_WHITE and code != _GP_K_SUM and code != _GP_K_PROD and code != _GP_K_POW:
            return True
    return False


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


def gp_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """The estimators' kernel table after the header (module note). `kind` 0 regressor, 1 classifier."""
    if len(words) < GP_SCHEMA_HEADER:
        raise Error("RuntimeError: mojolearn core: the Gaussian process schema packs " + String(GP_SCHEMA_HEADER)
            + " header words, got " + String(len(words)))
    var given = Int(words[GP_SCHEMA_KERNEL_COUNT])
    var prior_targets = words[GP_SCHEMA_PRIOR_TARGETS] if kind == 0 else 0.0  # before the table's counts take its word
    if given > 0:
        if len(words) > GP_SCHEMA_HEADER and Int(words[GP_SCHEMA_HEADER]) == GP_SPEC_COMPOUND:
            # scikit-learn 1.9.1 _gpc.py's words (its regressor fails on the compound's three-dimensional matrix)
            raise Error("ValueError: kernel cannot be a CompoundKernel")
        _kernel_table(words, given)
        words[GP_SCHEMA_KERNEL_COUNT] = prior_targets
        return
    words[GP_SCHEMA_KERNEL_COUNT] = prior_targets
    if len(words) > GP_SCHEMA_HEADER:
        words.resize(GP_SCHEMA_HEADER, 0.0)
    words[3] = 0.0  # optimize: the default kernel has no free hyperparameter
    words[8] = 3.0
    words[9] = 1.0
    words[10] = 0.0
    words[11] = 0.0
    words.append(Float64(_GP_K_CONST))  # kinds
    words.append(Float64(_GP_K_RBF))
    words.append(Float64(_GP_K_PROD))
    words.append(1.0)  # parameters: the constant's value
    words.append(0.0)
    words.append(0.0)
    words.append(0.0)  # lengths: RBF's one length scale
    words.append(1.0)
    words.append(0.0)
    words.append(1.0)  # scales: RBF's length_scale
    words.append(0.0)  # targets: every node fixed
    words.append(0.0)
    words.append(0.0)


def _kernel_table(mut words: List[Float64], given: Int) raises:
    """A kernel specification's canonical words (packed after the header, `given` of them) moved into the member's
    table (module note)."""
    var counts = gp_spec_counts(words, GP_SCHEMA_HEADER, given)
    var n = counts[0]
    var s = counts[1]
    var f = counts[2]
    var b = counts[3]
    var spec = List[Float64](capacity=given)
    for i in range(given):  # small-loop(the kernel specification's words, once per construction)
        spec.append(words[GP_SCHEMA_HEADER + i])
    words.resize(GP_SCHEMA_HEADER, 0.0)
    words[8] = Float64(n)
    words[9] = Float64(s)
    words[10] = Float64(f)
    words[11] = Float64(b)
    if f == 0:
        words[3] = 0.0  # the optimizer needs a free hyperparameter
    var at = GP_SPEC_HEAD
    for i in range(3 * n + s):  # small-loop(kinds, parameters, lengths and scales of the table)
        words.append(spec[at + i])
    at += 3 * n + s
    for i in range(n):  # small-loop(the nodes' targets)
        words.append(spec[at + i])
    at += n
    for i in range(b):  # small-loop(the free values' bound words)
        words.append(spec[at + i])


def gp_kernel_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """A kernel specification's canonical words from its packed parameters (module note): a leaf (kinds 2-7), a pair
    (8 Sum, 9 Product) or a CompoundKernel (10), whose packed words are its canonical ones. Once per construction."""
    if kind == GP_SPEC_COMPOUND:
        _ = gp_compound_parts(words)
        return
    if kind == GP_SPEC_SUM or kind == GP_SPEC_PRODUCT:
        _pair_finish(kind, words)
        return
    if kind == GP_SPEC_POW:
        _power_finish(words)
        return
    if kind >= GP_SPEC_RATQUAD and kind <= GP_SPEC_PAIRWISE:
        _table_finish(kind, words)
        return
    if len(words) < _LEAF_WORDS:
        raise Error("RuntimeError: mojolearn core: a GP kernel specification packs " + String(_LEAF_WORDS)
            + " words, got " + String(len(words)))
    var s = Int(words[_LEAF_SCALES])
    var fixed = words[_LEAF_FIXED] != 0.0
    var bound_words = Int(words[_LEAF_BOUNDS])
    var free = 0 if fixed else (s if s > 0 else 1)
    if (not fixed and bound_words != 2 * free) or len(words) != _LEAF_WORDS + s + bound_words:
        raise Error("RuntimeError: mojolearn core: a GP kernel specification's packed bounds do not match its "
            + "hyperparameters")
    var node = _GP_K_CONST
    var parameter = words[_LEAF_VALUE]
    if kind == GP_SPEC_WHITE:
        node = _GP_K_WHITE
    elif kind == GP_SPEC_RBF:
        node = _GP_K_RBF
        parameter = 0.0  # RBF's node carries no parameter (`RBF._nodes`: (RBF, 0.0, length_scale))
    elif kind == GP_SPEC_MATERN:
        node = _GP_K_MATERN  # its parameter is nu
    elif kind == GP_SPEC_TANIMOTO:
        node = _GP_K_TANIMOTO
    elif kind == GP_SPEC_MINMAX:
        node = _GP_K_MINMAX
    elif kind != GP_SPEC_CONSTANT:
        raise Error("RuntimeError: mojolearn core: GP family kind " + String(kind) + " is no kernel specification")
    var raw = List[Float64]()
    swap(raw, words)  # the packed words moved out; `words` is empty and takes the canonical ones
    words.append(Float64(kind))
    words.append(1.0)  # N
    words.append(Float64(s))  # S
    words.append(Float64(free))  # F
    words.append(Float64(2 * free))  # B
    words.append(Float64(node))  # kinds
    words.append(parameter)  # parameters
    words.append(Float64(s))  # lengths
    for i in range(s):  # small-loop(the leaf's length scales)
        words.append(raw[_LEAF_WORDS + i])
    words.append(0.0 if fixed else (2.0 if s > 0 else 1.0))  # target: 0 fixed, 1 the parameter, 2 the length scales
    if not fixed:
        for i in range(bound_words):  # small-loop(one (low, high) pair per free value)
            words.append(raw[_LEAF_WORDS + s + i])


def _table_finish(kind: Int, mut words: List[Float64]) raises:
    """A table leaf's canonical words (module note)."""
    if len(words) < _TABLE_WORDS:
        raise Error("RuntimeError: mojolearn core: a GP kernel specification packs " + String(_TABLE_WORDS)
            + " words, got " + String(len(words)))
    var raw = List[Float64]()
    swap(raw, words)  # the packed words moved out; `words` is empty and takes the canonical ones
    var node = _GP_K_RATQUAD + kind - GP_SPEC_RATQUAD
    var table: List[Float64] = [raw[1]]
    var parameter = 0.0
    var two = kind == GP_SPEC_RATQUAD or kind == GP_SPEC_EXPSINE
    if two:
        table.append(raw[2])
    elif kind == GP_SPEC_PAIRWISE:
        node = _GP_K_PAIRWISE
        parameter = raw[2]
        table.append(raw[6])
        table.append(raw[7])
    var first = raw[_TABLE_FIRST] == 0.0
    var second = two and raw[_TABLE_SECOND] == 0.0
    var target = GP_TARGET_NONE
    if first:
        target = GP_TARGET_SCALES if second or len(table) == 1 else GP_TARGET_FIRST
    elif second:
        target = GP_TARGET_SECOND
    var free = Int(first) + Int(second)
    words.append(Float64(kind))
    words.append(1.0)  # N
    words.append(Float64(len(table)))  # S
    words.append(Float64(free))  # F
    words.append(Float64(2 * free))  # B
    words.append(Float64(node))  # kinds
    words.append(parameter)  # parameters
    words.append(Float64(len(table)))  # lengths
    for i in range(len(table)):  # small-loop(the leaf's one to three values)
        words.append(table[i])
    words.append(Float64(target))
    if first:
        words.append(raw[_TABLE_FIRST + 1])
        words.append(raw[_TABLE_FIRST + 2])
    if second:
        words.append(raw[_TABLE_SECOND + 1])
        words.append(raw[_TABLE_SECOND + 2])


def _power_finish(mut words: List[Float64]) raises:
    """Exponentiation's canonical words (module note): the operand's sections, each followed by the node's own word."""
    if len(words) < _PAIR_WORDS or len(words) != _PAIR_WORDS + Int(words[2]):
        raise Error(GP_NOT_A_KERNEL)
    var counts = gp_spec_counts(words, _PAIR_WORDS, Int(words[2]))
    var n = counts[0]
    var s = counts[1]
    var raw = List[Float64]()
    swap(raw, words)  # the packed words moved out; `words` is empty and takes the canonical ones
    words.append(Float64(GP_SPEC_POW))
    words.append(Float64(n + 1))  # N
    words.append(Float64(s))  # S
    words.append(Float64(counts[2]))  # F
    words.append(Float64(counts[3]))  # B
    _section(raw, _PAIR_WORDS, n, s, 0, n, words)  # kinds
    words.append(Float64(_GP_K_POW))
    _section(raw, _PAIR_WORDS, n, s, n, n, words)  # parameters
    words.append(raw[1])
    _section(raw, _PAIR_WORDS, n, s, 2 * n, n, words)  # lengths
    words.append(0.0)
    _section(raw, _PAIR_WORDS, n, s, 3 * n, s, words)  # scales
    _section(raw, _PAIR_WORDS, n, s, 3 * n + s, n, words)  # targets
    words.append(Float64(GP_TARGET_NONE))
    _section(raw, _PAIR_WORDS, n, s, 4 * n + s, counts[3], words)  # bounds


def _pair_finish(kind: Int, mut words: List[Float64]) raises:
    """Sum / Product of two kernel specifications (k1's canonical words then k2's, after the pair's three words):
    `_Combined._nodes()` / `_hyper()` (bindings/mojolearn/_gp_impl.py) in canonical words."""
    if len(words) < _PAIR_WORDS:
        raise Error("RuntimeError: mojolearn core: a GP kernel Sum / Product packs " + String(_PAIR_WORDS)
            + " words, got " + String(len(words)))
    var c1 = Int(words[1])
    var c2 = Int(words[2])
    if c1 <= 0 or c2 <= 0 or len(words) != _PAIR_WORDS + c1 + c2:
        raise Error(GP_NOT_A_KERNEL)
    var a = _PAIR_WORDS
    var b_at = _PAIR_WORDS + c1
    var one = gp_spec_counts(words, a, c1)
    var two = gp_spec_counts(words, b_at, c2)
    var n1 = one[0]
    var s1 = one[1]
    var n2 = two[0]
    var s2 = two[1]
    var raw = List[Float64]()
    swap(raw, words)  # the packed words moved out; `words` is empty and takes the canonical ones
    words.append(Float64(kind))
    words.append(Float64(n1 + n2 + 1))  # N
    words.append(Float64(s1 + s2))  # S
    words.append(Float64(one[2] + two[2]))  # F
    words.append(Float64(one[3] + two[3]))  # B
    var op = Float64(_GP_K_SUM if kind == GP_SPEC_SUM else _GP_K_PROD)
    # each section: k1's, then k2's, then the operator node's (none for scales and bounds)
    _section(raw, a, n1, s1, 0, n1, words)  # kinds
    _section(raw, b_at, n2, s2, 0, n2, words)
    words.append(op)
    _section(raw, a, n1, s1, n1, n1, words)  # parameters
    _section(raw, b_at, n2, s2, n2, n2, words)
    words.append(0.0)
    _section(raw, a, n1, s1, 2 * n1, n1, words)  # lengths
    _section(raw, b_at, n2, s2, 2 * n2, n2, words)
    words.append(0.0)
    _section(raw, a, n1, s1, 3 * n1, s1, words)  # scales
    _section(raw, b_at, n2, s2, 3 * n2, s2, words)
    _section(raw, a, n1, s1, 3 * n1 + s1, n1, words)  # targets
    _section(raw, b_at, n2, s2, 3 * n2 + s2, n2, words)
    words.append(0.0)  # the operator node is fixed
    _section(raw, a, n1, s1, 4 * n1 + s1, one[3], words)  # bounds
    _section(raw, b_at, n2, s2, 4 * n2 + s2, two[3], words)


def _section(raw: List[Float64], at: Int, n: Int, s: Int, offset: Int, count: Int, mut words: List[Float64]):
    """Append `count` words of one specification's table, from `offset` past its head."""
    var first = at + GP_SPEC_HEAD + offset
    for i in range(count):  # small-loop(one section of one operand's table)
        words.append(raw[first + i])
    _ = n
    _ = s


def gp_kernel_bounds_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                          validate: Bool) raises:
    """A leaf kernel's `*_bounds` (module note): "fixed" -> word 3 = 1; a pair or one pair per hyperparameter ->
    word 4 the bound word count, the pairs (expanded: one per hyperparameter) after the length scales. The
    hyperparameter count is the length-scale count (RBF, Matern: `length_scale`'s values) or 1. `validate` False:
    pack only."""
    var count = 1
    if e.kind == GP_SPEC_RBF or e.kind == GP_SPEC_MATERN:
        var ls_at = schema_param_index(e, "length_scale")
        if ls_at >= 0 and ls_at < len(finals):
            ref ls = finals[ls_at]
            if ls.kind == SCHEMA_VALUE_NUMBERS or ls.kind == SCHEMA_VALUE_ARRAY:
                count = lent_len(ls)  # a LENT length_scale's count (lane LENT: its elements stay the caller's)
    var pairs = List[Float64]()
    var said = _bounds_read(finals[at], count, validate, pairs)
    if said == _BOUNDS_FIXED:
        _put(words, _LEAF_FIXED, 1.0)
    elif said == _BOUNDS_PAIRS:
        _put(words, _LEAF_BOUNDS, Float64(2 * count))
        words.extend(pairs^)  # one pair per hyperparameter, after the length scales


#: What a `*_bounds` value says (`_bounds_read`)
comptime _BOUNDS_REFUSED = 0
comptime _BOUNDS_FIXED = 1
comptime _BOUNDS_PAIRS = 2


def _bounds_read(value: SchemaValue, count: Int, validate: Bool, mut pairs: List[Float64]) raises -> Int:
    """A `*_bounds` value of `count` hyperparameters read as the door's `_kernel_bounds_input`: "fixed", or one (low,
    high) for all of them or each, appended to `pairs` one per hyperparameter; anything else refused in its words."""
    if value.kind == SCHEMA_VALUE_TEXT:
        if value.text != "fixed":
            _ = schema_hook_refuse(validate, "ValueError: GP kernel bounds must be a pair or 'fixed'")
            return _BOUNDS_REFUSED
        return _BOUNDS_FIXED
    # the door's `_kernel_input` shape: (2,) one pair for every hyperparameter, (count, 2) one pair each
    var pair = False
    var listed = False
    if value.kind == SCHEMA_VALUE_NUMBERS or (value.kind == SCHEMA_VALUE_ARRAY and value.cols == 0):
        pair = len(value.numbers) == 2
    elif value.kind == SCHEMA_VALUE_ARRAY:
        listed = value.cols == 2 and len(value.numbers) == 2 * count
    if not pair and not listed:
        _ = schema_hook_refuse(validate, "ValueError: GP kernel bounds must be a pair or one pair per hyperparameter")
        return _BOUNDS_REFUSED
    for i in range(count):  # small-loop(one bound pair per hyperparameter)
        var offset = 0 if pair else 2 * i
        var low = value.numbers[offset]
        var high = value.numbers[offset + 1]
        if not (low - low == 0.0 and high - high == 0.0 and 0.0 < low and low <= high):
            _ = schema_hook_refuse(validate,
                "ValueError: every GP kernel bound must be finite and positive with low <= high")
            return _BOUNDS_REFUSED
        pairs.append(low)
        pairs.append(high)
    return _BOUNDS_PAIRS


def gp_kernel_table_bounds_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                                validate: Bool) raises:
    """A table leaf's `*_bounds` (module note): the first hyperparameter's at words 3 .. 5, the second's at 6 .. 8."""
    var slot = _TABLE_FIRST
    if (e.kind == GP_SPEC_RATQUAD and at == schema_param_index(e, "length_scale_bounds")) or (
            e.kind == GP_SPEC_EXPSINE and at == schema_param_index(e, "periodicity_bounds")):
        slot = _TABLE_SECOND
    var pairs = List[Float64]()
    var said = _bounds_read(finals[at], 1, validate, pairs)
    if said == _BOUNDS_FIXED:
        _put(words, slot, 1.0)
    elif said == _BOUNDS_PAIRS:
        _put(words, slot, 0.0)
        _put(words, slot + 1, pairs[0])
        _put(words, slot + 2, pairs[1])


#: core/member_param_tree.mojo SCHEMA_VALUE_TREE and TREE_DICT (restated, as neighbors/metric_params_schema.mojo does)
comptime _TREE = 16
comptime _TREE_DICT = 22


def gp_pairwise_kwargs_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                            validate: Bool) raises:
    """PairwiseKernel's pairwise_kernels_kwargs: coef0 into word 6, degree into word 7, scikit-learn's defaults (1 and 3)
    for what is not given (None included: the schema runs this hook on its default). A value of None leaves its key
    out."""
    ref given = finals[at]  # read in place
    var names = List[String]()
    var values = List[Float64]()
    var wrong = String("")
    if given.kind == SCHEMA_VALUE_DICT:
        if len(given.keys) != len(given.numbers):
            wrong = "TypeError: pairwise_kernels_kwargs keywords must be strings"
        for k in range(len(given.keys) if wrong.byte_length() == 0 else 0):  # small-loop(the dict's keys)
            if k < len(given.texts) and given.texts[k].byte_length() > 0:
                wrong = "TypeError: pairwise_kernels_kwargs[" + schema_repr_text(given.keys[k]) + "] takes a number"
                break
            if given.numbers[k] == given.numbers[k]:  # NaN: the C form's None
                names.append(given.keys[k].copy())
                values.append(given.numbers[k])
    elif given.kind == _TREE:
        # a dict of numbers: the node of the dict (its count above the low byte), then a text and a value per key
        var count = Int(given.exact[0]) >> 8 if len(given.exact) > 1 and Int(given.exact[0]) & 255 == _TREE_DICT else -1
        if count < 0 or len(given.exact) != 2 * (1 + 2 * count) or len(given.texts) < 1 + 2 * count:
            wrong = "TypeError: pairwise_kernels_kwargs must be a dict of numbers or None"
        for k in range(count if wrong.byte_length() == 0 else 0):  # small-loop(the dict's keys)
            var key = 1 + 2 * k
            var code = Int(given.exact[2 * (key + 1)]) & 255
            if Int(given.exact[2 * key]) & 255 != SCHEMA_VALUE_TEXT:
                wrong = "TypeError: pairwise_kernels_kwargs keywords must be strings"
                break
            if code == SCHEMA_VALUE_NONE:
                continue
            if code == SCHEMA_VALUE_INT:
                values.append(Float64(Int(given.exact[2 * (key + 1) + 1])))
            elif code == SCHEMA_VALUE_FLOAT and key + 1 < len(given.numbers):
                values.append(given.numbers[key + 1])
            else:
                wrong = "TypeError: pairwise_kernels_kwargs[" + schema_repr_text(given.texts[key]) + "] takes a number"
                break
            names.append(given.texts[key].copy())
    var coef0 = 1.0
    var degree = 3.0
    for k in range(len(names) if wrong.byte_length() == 0 else 0):  # small-loop(the dict's keys)
        var x = values[k]
        if names[k] == "coef0":
            coef0 = x
            if x - x != 0.0:
                wrong = "ValueError: PairwiseKernel: coef0 must be a finite number"
        elif names[k] == "degree":
            degree = x
            if x - x != 0.0 or x < 1.0:
                wrong = ("InvalidParameterError: The 'degree' parameter of polynomial_kernel must be a float in the range "
                    + "[1, inf)")
        elif names[k] == "gamma":
            wrong = "TypeError: pairwise_kernels() got multiple values for keyword argument 'gamma'"
        else:
            wrong = ("TypeError: PairwiseKernel: pairwise_kernels_kwargs takes 'coef0' and 'degree', got "
                + schema_repr_text(names[k]))
    if wrong.byte_length() > 0:
        _ = schema_hook_refuse(validate, wrong)
        return
    _put(words, _TABLE_SECOND, coef0)
    _put(words, _TABLE_SECOND + 1, degree)


def _put(mut words: List[Float64], at: Int, x: Float64):
    while len(words) <= at:  # small-loop(the leaf's fixed words, once per pack)
        words.append(0.0)
    words[at] = x
