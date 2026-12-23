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
    (bindings/gpr_member_public_door.mojo:111-169: `gp_kernel_arrays` + `gp_free`). The classifier fits its kernel as
    given, and since lane w708 keeps the table's free values and bounds too: log_marginal_likelihood(theta) moves
    them, and `kernel_` names them (its theta and bounds, as scikit-learn's).
  Word 3 (optimize) is the optimizer's code AND a free hyperparameter (the door's `optimizer is not None and
  len(free.values) > 0`): 0 when F is 0, and always 0 for the classifier. Word 7 is then the regressor's n_targets (0
  None; lane w708), 0 for the classifier.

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
  `gp_kernel_bounds_hook` reads a leaf's `*_bounds` value as the door's `_kernel_bounds_input`
  (bindings/gp_kernel_public_native_door.mojo:376-393): "fixed", one pair for every hyperparameter, or one pair per
  hyperparameter (an ARRAY of rows x 2), each finite and positive with low <= high, in the door's words; the pairs
  expanded (one per hyperparameter) after the length scales.

Python-free; once per construction. Serial by nature.
"""
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NUMBERS
from core.member_schema_types import SCHEMA_VALUE_ARRAY
from core.member_lent import lent_len  # lane LENT: another param's lent view is counted, not read as `numbers`
from core.member_schema_text import schema_param_index, schema_hook_refuse

#: gaussian_process/checks/kernels.mojo GP_K_* (the member's node kind codes; bindings/mojolearn/_gp_impl.py _K_*)
comptime _GP_K_CONST = 0
comptime _GP_K_WHITE = 1
comptime _GP_K_RBF = 2
comptime _GP_K_MATERN = 3
comptime _GP_K_SUM = 4
comptime _GP_K_PROD = 5
comptime _GP_K_TANIMOTO = 6
comptime _GP_K_MINMAX = 7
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
    """A GP family kind that is a kernel specification (2-9)."""
    return kind >= GP_SPEC_CONSTANT and kind <= GP_SPEC_PRODUCT


def gp_spec_is_state(kind: Int) -> Bool:
    """A GP family kind whose state is a specification: a kernel (2-9) or a CompoundKernel (10)."""
    return kind >= GP_SPEC_CONSTANT and kind <= GP_SPEC_COMPOUND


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
        _kernel_table(kind, words, given)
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


def _kernel_table(kind: Int, mut words: List[Float64], given: Int) raises:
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
    if f == 0 or kind == 1:
        # the classifier's kernel is fitted as given; the regressor's optimizer needs a free hyperparameter
        words[3] = 0.0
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
    var raw = words.copy()
    words.resize(0, 0.0)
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
    var raw = words.copy()
    words.resize(0, 0.0)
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
    var value = finals[at].copy()
    var count = 1
    if e.kind == GP_SPEC_RBF or e.kind == GP_SPEC_MATERN:
        var ls_at = schema_param_index(e, "length_scale")
        if ls_at >= 0 and ls_at < len(finals):
            ref ls = finals[ls_at]
            if ls.kind == SCHEMA_VALUE_NUMBERS or ls.kind == SCHEMA_VALUE_ARRAY:
                count = lent_len(ls)  # a LENT length_scale's count (lane LENT: its elements stay the caller's)
    if value.kind == SCHEMA_VALUE_TEXT:
        if value.text != "fixed":
            _ = schema_hook_refuse(validate, "ValueError: GP kernel bounds must be a pair or 'fixed'")
            return
        _put(words, _LEAF_FIXED, 1.0)
        return
    # the door's `_kernel_input` shape: (2,) one pair for every hyperparameter, (count, 2) one pair each
    var pair = False
    var listed = False
    if value.kind == SCHEMA_VALUE_NUMBERS or (value.kind == SCHEMA_VALUE_ARRAY and value.cols == 0):
        pair = len(value.numbers) == 2
    elif value.kind == SCHEMA_VALUE_ARRAY:
        listed = value.cols == 2 and len(value.numbers) == 2 * count
    if not pair and not listed:
        _ = schema_hook_refuse(validate, "ValueError: GP kernel bounds must be a pair or one pair per hyperparameter")
        return
    for i in range(count):  # small-loop(one bound pair per hyperparameter)
        var offset = 0 if pair else 2 * i
        var low = value.numbers[offset]
        var high = value.numbers[offset + 1]
        if not (low - low == 0.0 and high - high == 0.0 and 0.0 < low and low <= high):
            _ = schema_hook_refuse(validate,
                "ValueError: every GP kernel bound must be finite and positive with low <= high")
            return
    _put(words, _LEAF_BOUNDS, Float64(2 * count))
    for i in range(count):  # small-loop(the expanded pairs, after the length scales)
        var offset = 0 if pair else 2 * i
        words.append(value.numbers[offset])
        words.append(value.numbers[offset + 1])


def _put(mut words: List[Float64], at: Int, x: Float64):
    while len(words) <= at:  # small-loop(the leaf's fixed words, once per pack)
        words.append(0.0)
    words[at] = x
