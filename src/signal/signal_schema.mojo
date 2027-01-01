# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SIGNAL SCHEMA'S PARAMETER HOOKS (lane N-SIGSPEC, pass 3, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C16): the
names the signal door reads with its own helpers (bindings/signal_door.mojo), read here in the same words so the C
path of core/schema/signal.json refuses what the door refuses, as the door says it:

  pelt_model_hook      Pelt `model` (pack word 1): `_text` (a str, lower-cased), then 'l2' only
                       (bindings/signal_door.mojo:2008-2010); packs 0
  csp_cov_params_hook  CSP's and SPoC's `cov_method_params` (core/schema/csp.json; lane w1373): its own note
  wavelet_name_hook    WaveletPacket `wavelet` (pack word 1): core/signal_lengths.mojo `wavelet_order` (pywt's unknown
                       name, "dmey", else the wavelet's code); packs the code (WaveletFilters' argument)
  wave_mode_hook       WaveletPacket `mode` (pack word 2): `_wave_mode` (:1462-1480: a str, lower-cased; pywt's
                       nine modes and short names; any other name pywt's words); packs the SIG_EXT_* code
                       (signal/sig_body.mojo)
  wp_path_hook         WaveletPacket.__getitem__ `path` (option word 0): a node path of 'a' / 'd' characters packs
                       [0] its level (its length) and [1] its natural index (a = 0, d = 1, the first character the
                       most significant bit: the order `_wp_paths(level, False)` lists); a path that is no node
                       (another character, or not a str: the door's dict lookup misses, `_wp_missing`) packs [0] -1,
                       [2] the byte count of Python's repr of the value and [3..] those bytes, ONE BYTE PER WORD (a
                       small whole number: the call's option words are SUMMED with the state's call words,
                       core/member_host_door.mojo `member_host_call`, which keeps such words exact, where eight
                       bytes in one float64 word could be a NaN or a negative zero the sum would change); the member
                       refuses it with the maxlevel it holds (signal/signal_member.mojo `_wp_node`), as `_wp_missing`
                       does.

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). Python-free; once per stage of a construction or a call, never per row. Serial by nature.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_DICT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT,
    SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT,
)
from core.member_schema_text import (
    schema_word_put, schema_hook_refuse, schema_param_index, schema_repr_text, schema_text_format, schema_text_repr,
)
from core.signal_lengths import wave_mode_code, wavelet_order

#: wp_path_hook's option words (signal/signal_member.mojo reads them by these indexes)
comptime WP_PATH_LEVEL = 0
comptime WP_PATH_INDEX = 1
comptime WP_PATH_TEXT_BYTES = 2
comptime WP_PATH_TEXT_AT = 3


def _not_text(e: SchemaEstimator, at: Int, value: SchemaValue, validate: Bool) raises:
    """A value that is not a str: the param's own kind text (the door's `_text` / `_wavelet_order` TypeError; the
    reader's kind phase refuses these kinds first, so this is its guard for a caller that skips it)."""
    ref texts = e.params[at].kind_texts
    var text = texts[value.kind].copy() if value.kind < len(texts) else texts[0].copy()
    _ = schema_hook_refuse(validate, schema_text_format(text, value, e.name))


def pelt_model_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                    validate: Bool) raises:
    """Pelt `model` (module note): 'l2' (any case) packs 0; another str is refused naming its lower-cased text."""
    ref value = finals[at]  # read in place (care-trees-stats: was a whole SchemaValue copy per hook call)
    if value.kind != SCHEMA_VALUE_TEXT:
        _not_text(e, at, value, validate)
        return
    var model = value.text.lower()
    if model != "l2":
        _ = schema_hook_refuse(validate, "ValueError: mojolearn.signal.Pelt: model='" + model
            + "' is not available; use model='l2'")
        return
    schema_word_put(words, e.params[at].index, 0.0)


#: csp_cov_params_hook: core/member_param_tree.mojo's node kinds (restated, as neighbors/metric_params_schema.mojo restates
#: them) and signal/csp.mojo's CSP_W_REG, CSP_W_REG_VALUE and CSP_REG_FIXED
comptime _TREE = 16
comptime _TREE_LIST = 20
comptime _TREE_TUPLE = 21
comptime _TREE_DICT = 22
comptime _CSP_REG_WORD = 2
comptime _CSP_REG_VALUE_WORD = 3
comptime _CSP_REG_FIXED = 1.0


struct _CovParam(Copyable, Movable):
    """One argument of cov_method_params: its estimator, its keyword, its numbers, and whether it was None."""
    var estimator: String
    var name: String
    var values: List[Float64]
    var none: Bool

    def __init__(out self, var estimator: String, var name: String):
        self.estimator = estimator^
        self.name = name^
        self.values = List[Float64]()
        self.none = False


def _tree_kind(given: SchemaValue, j: Int) -> Int:
    """The kind of TREE node `j`, -1 past the end."""
    return Int(given.exact[2 * j]) & 255 if 2 * j + 1 < len(given.exact) else -1


def _tree_number(given: SchemaValue, j: Int, mut values: List[Float64]) -> Bool:
    """Number (or bool) node `j` appended; False for another node."""
    var kind = _tree_kind(given, j)
    if kind == SCHEMA_VALUE_FLOAT and j < len(given.numbers):
        values.append(given.numbers[j])
        return True
    if kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_BOOL:
        values.append(Float64(Int(given.exact[2 * j + 1])))
        return True
    return False


def _cov_params(given: SchemaValue, mut found: List[_CovParam]) -> Bool:
    """The arguments of {estimator: {keyword: value}}: a dict of the caller's language (a TREE), or a flat one whose keys are
    'estimator.keyword' ('shrunk.shrinkage.0' for a list's element). False for any other value."""
    if given.kind == SCHEMA_VALUE_DICT:
        for k in range(len(given.keys)):  # small-loop(the arguments of one dict)
            var parts = given.keys[k].split(".")
            if len(parts) < 2 or len(parts) > 3 or k >= len(given.numbers) or (
                    k < len(given.texts) and given.texts[k].byte_length() > 0):
                return False
            var last = len(found) - 1
            if len(parts) == 2 or last < 0 or found[last].estimator != String(parts[0]) or found[last].name != String(parts[1]):
                found.append(_CovParam(String(parts[0]), String(parts[1])))
                last += 1
            if given.numbers[k] != given.numbers[k]:
                found[last].none = True
            else:
                found[last].values.append(given.numbers[k])
        return True
    if given.kind != _TREE or _tree_kind(given, 0) != _TREE_DICT:
        return False
    var j = 1
    for _ in range(Int(given.exact[0]) >> 8):  # small-loop(the estimators named)
        if _tree_kind(given, j) != SCHEMA_VALUE_TEXT or j >= len(given.texts) or _tree_kind(given, j + 1) != _TREE_DICT:
            return False
        var estimator = given.texts[j].copy()
        var count = Int(given.exact[2 * (j + 1)]) >> 8
        j += 2
        for _ in range(count):  # small-loop(one estimator's arguments)
            if _tree_kind(given, j) != SCHEMA_VALUE_TEXT or j >= len(given.texts):
                return False
            var one = _CovParam(estimator.copy(), given.texts[j].copy())
            j += 1
            var kind = _tree_kind(given, j)
            var items = 1
            if kind == _TREE_LIST or kind == _TREE_TUPLE:
                items = Int(given.exact[2 * j]) >> 8
                j += 1
            elif kind == SCHEMA_VALUE_NONE:
                one.none = True
                items = 0
                j += 1
            for _ in range(items):  # small-loop(the values of one argument)
                if not _tree_number(given, j, one.values):
                    return False
                j += 1
            found.append(one^)
    return True


def _cov_params_refused(reg: String, e_name: String, found: List[_CovParam], mut words: List[Float64]) -> String:
    """The words of the arguments for the estimator `reg` names, or the refusal ("" none). MNE reads the named estimator's
    arguments alone; the others are checked for their estimator's name and left."""
    for k in range(len(found)):  # small-loop(the arguments given)
        ref one = found[k]
        var known = False
        for name in ["auto", "empirical", "diagonal_fixed", "ledoit_wolf", "oas", "shrunk", "pca", "factor_analysis",
                     "shrinkage"]:  # small-loop(MNE's nine estimators)
            known = known or one.estimator == String(name)
        if not known:
            return "ValueError: key (" + schema_repr_text(one.estimator) + ") must be one of MNE's covariance estimators"
        if one.estimator != reg or one.name == "store_precision":
            continue  # (the precision is never answered, kept or not)
        if one.name == "assume_centered":
            if not one.none and len(one.values) == 1 and one.values[0] != 0.0:
                continue  # MNE's own setting
            return ("NotImplementedError: " + e_name + ": cov_method_params with assume_centered=False is not served; take the "
                + "mean out of the epochs before the fit")
        if one.name == "block_size" and reg == "ledoit_wolf":
            continue  # scikit-learn's memory setting: it changes no value
        if one.name != "shrinkage" or (reg != "shrinkage" and reg != "shrunk"):
            return ("TypeError: the covariance estimator " + schema_repr_text(reg) + " got an unexpected keyword argument "
                + schema_repr_text(one.name))
        if len(one.values) != 1:
            return ("NotImplementedError: " + e_name + ": cov_method_params takes one shrinkage; the grid of 'shrunk' is "
                + "np.logspace(-4, 0, 30)")
        if not (one.values[0] >= 0.0 and one.values[0] <= 1.0):
            return String("ValueError: 0 <= shrinkage <= 1 for covariance regularization.")
        # (a grid of one value is that shrinkage: nothing is held out to choose it)
        schema_word_put(words, _CSP_REG_WORD, _CSP_REG_FIXED)
        schema_word_put(words, _CSP_REG_VALUE_WORD, one.values[0])
    return String("")


def csp_cov_params_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                        validate: Bool) raises:
    """CSP's and SPoC's `cov_method_params` (lane w1373; mne.cov's `method_params`): {estimator: {keyword: value}}, read for
    the estimator `reg` names, after reg's own words, which a shrinkage given here replaces. None: reg's words stand. Once
    per stage of a construction."""
    ref given = finals[at]  # read in place
    if given.kind == SCHEMA_VALUE_NONE:
        return
    var reg = String("empirical")
    var reg_at = schema_param_index(e, "reg")
    if reg_at >= 0 and reg_at < len(finals):
        if finals[reg_at].kind == SCHEMA_VALUE_TEXT:
            reg = finals[reg_at].text.copy()
        elif finals[reg_at].kind != SCHEMA_VALUE_NONE:
            _ = schema_hook_refuse(validate, "ValueError: If reg is a float, method_params must be None (got <class 'dict'>)")
            return
    var found = List[_CovParam]()
    var refusal = String("")
    if not _cov_params(given, found):
        refusal = "TypeError: " + e.name + ": cov_method_params must be None or a dict of a dict of numbers an estimator"
    else:
        refusal = _cov_params_refused(reg, e.name, found, words)
    if refusal.byte_length() > 0:
        _ = schema_hook_refuse(validate, refusal)


def wavelet_name_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                      validate: Bool) raises:
    """WaveletPacket `wavelet` (module note): a discrete wavelet packs its code (core/signal_lengths.mojo
    `wavelet_order`); "dmey" and unknown names are refused (the name as given: it is not lower-cased)."""
    ref value = finals[at]  # read in place (care-trees-stats: was a whole SchemaValue copy per hook call)
    if value.kind != SCHEMA_VALUE_TEXT:
        _not_text(e, at, value, validate)
        return
    var order = wavelet_order(value.text)
    if order == -1:
        _ = schema_hook_refuse(validate, "ValueError: Unknown wavelet name '" + value.text
            + "', check wavelist() for the list of available builtin wavelets.")
        return
    if order == 0:
        _ = schema_hook_refuse(validate, "ValueError: mojolearn.signal.WaveletPacket: the wavelet '" + value.text
            + "' is not available (its filter is a table that no formula gives); use sym20 or coif17 for a smooth, nearly "
            + "symmetric one")
        return
    schema_word_put(words, e.params[at].index, Float64(order))


def wave_mode_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                   validate: Bool) raises:
    """WaveletPacket `mode` (module note): pywt's extension modes and short names, lower-cased first as the door's
    `_text` does; any other name is refused in pywt's words."""
    ref value = finals[at]  # read in place (care-trees-stats: was a whole SchemaValue copy per hook call)
    if value.kind != SCHEMA_VALUE_TEXT:
        _not_text(e, at, value, validate)
        return
    var s = value.text.lower()
    var code = wave_mode_code(s)
    if code < 0:
        _ = schema_hook_refuse(validate, "ValueError: Unknown mode name '" + s + "'.")
        return
    schema_word_put(words, e.params[at].index, Float64(code))


def wp_path_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                 validate: Bool) raises:
    """WaveletPacket.__getitem__ `path` (module note): packs a node path's level and natural index, or -1 and the
    bytes of the value's repr for a path that names no node (the member refuses it with its maxlevel). Never
    refuses itself: the door's refusal needs the tree's maxlevel, which the state holds."""
    ref value = finals[at]  # read in place (care-trees-stats: was a whole SchemaValue copy per hook call)
    var base = e.params[at].index
    if value.kind == SCHEMA_VALUE_TEXT:
        var bytes = value.text.as_bytes()
        var index = 0
        var node = True
        for i in range(len(bytes)):  # small-loop(the characters of one node path: its level, a handful)
            var c = Int(bytes[i])
            if c == ord("a"):
                index = index * 2
            elif c == ord("d"):
                index = index * 2 + 1
            else:
                node = False
                break
        if node and len(bytes) < 63:
            schema_word_put(words, base + WP_PATH_LEVEL, Float64(len(bytes)))
            schema_word_put(words, base + WP_PATH_INDEX, Float64(index))
            return
    var shown = schema_text_repr(value)
    var shown_bytes = shown.as_bytes()
    schema_word_put(words, base + WP_PATH_LEVEL, -1.0)
    schema_word_put(words, base + WP_PATH_INDEX, 0.0)
    schema_word_put(words, base + WP_PATH_TEXT_BYTES, Float64(len(shown_bytes)))
    for i in range(len(shown_bytes)):  # small-loop(the bytes of one refused path's repr)
        schema_word_put(words, base + WP_PATH_TEXT_AT + i, Float64(Int(shown_bytes[i])))
