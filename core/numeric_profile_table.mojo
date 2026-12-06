# SPDX-License-Identifier: Apache-2.0
"""THE NUMERIC PROFILE REGISTRY IN CORE (lane P3-F9, 2026-12-06): the four public profile functions of
`mojolearn` (`numeric_profile`, `set_numeric_profile`, `numeric_profiles`, `numeric_profile_measured`;
bindings/mojolearn/_numeric_profile.py `default_profile`, `set_default_profile`, `profiles`, `measured`) as core data and
core functions, with the Python package's defaults and refusal texts (their native body: bindings/
numeric_profile_native_door.mojo `_canonical`, `_use`, `_available`, `_default`, `_profiles`, `numeric_profile_operation`
"measured" / "set_default"), so a C caller (and every generated adapter) reads and sets the same registry.

THE DATA is _numeric_profile.py's PROFILES, REJECTED, MEASURED, BASELINE, DEFAULT, TRAINING_DEFAULT, ENV and USES,
written here once. ONE COPY: the Python pass (spec 7.4) makes the Python door read these tables (its PROFILES dicts and
the door's registry admission are deleted then); until that pass the two copies are the same rows, and a changed row is
changed in both (named in RUN OWED of ~/mojolearn-evidence/briefs-20261206/p3-f9-RESULT.md as a drift check).

THE PROCESS DEFAULTS (Q8 of docs/plans/C_LIBRARY_PASS3_SPEC.md, answered here as a CORE default: the transformer models'
inference profile is resolved in core when the neural surface reaches C, so the default it reads lives in core): one
named process slot `MojolearnNumericProfileDefaultsV1` holding the inference and training defaults, each set at its first
read (inference: MOJOLEARN_NUMERIC_PROFILE when set, checked as Python checks it, else DEFAULT; training:
TRAINING_DEFAULT) or by `set_numeric_profile`. Every core library of the process (CPU and GPU columns) shares it, as the
Python process default is one per process. The Python package keeps its own `_defaults` dict until the Python pass.
Not locked: the function surface is one call at a time per process (capi/mojolearn_core.h THREADS, FUNCTIONS).

Cost: a profile name is compared against two rows; the JSON texts are a few hundred bytes, built per call. These
functions are asked once per model or once per process, never inside a loop. Serial by nature.
"""
from std.os import getenv
from core.shared_slot import SharedSlot
from core.member_schema_text import schema_repr_text, schema_float_repr

comptime NP_BASELINE = "fp32_v1"
comptime NP_DEFAULT = "fixed15_v1"
comptime NP_TRAINING_DEFAULT = "fp32_v1"
comptime NP_ENV = "MOJOLEARN_NUMERIC_PROFILE"
comptime NP_USE_INFERENCE = 0
comptime NP_USE_TRAINING = 1
#: Python's repr of USES, for the use refusal.
comptime _USES_REPR = "('inference', 'training')"
comptime _PROFILE_COUNT = 2


def _profile_name(i: Int) -> String:
    """The registered profiles, in PROFILES order (the baseline first)."""
    return String("fp32_v1") if i == 0 else String("fixed15_v1")


def _profile_index(name: String) -> Int:
    for i in range(_PROFILE_COUNT):  # small-loop(the two registered profiles)
        if _profile_name(i) == name:
            return i
    return -1


def _registered() -> String:
    """`_registered`: the names joined by ", "."""
    return String("fp32_v1, fixed15_v1")


def _rejected_reason(name: String) -> String:
    """REJECTED[name], "" when not rejected."""
    if name == "int8_v1":
        return String("MEASURED: int8 codes on both operands of every product (`int8i32.v1`) raised held-out perplexity "
            + "by 32.2 percent on enwik8 and 28.9 percent on pile_github (SmolLM2-360M, 2026-09-29), against a bar of 1 "
            + "percent; the int8 activation codes cause nearly all of it")
    if name == "fixed15_int8_attention_v1":
        return String("DROPPED BEFORE ITS WHOLE CONFIGURATION WAS MEASURED (2026-09-29): int8 codes on the attention "
            + "products alone read +0.6 percent on enwik8, which leaves little of a 1 percent bar, and int8 is not "
            + "offered anywhere else")
    return String("")


def _row_note(i: Int) -> String:
    if i == 0:
        return String("the baseline: every family, every trainer; the default before 2026-09-29 and every identity "
            + "record made before then")
    return String("15-bit integer codes with one power-of-two scale per row, exact integer sums (the projections, the "
        + "head and Q.K^T; P.V stays on fp32.v1); the default inference profile of the transformer models; the same "
        + "bits on NVIDIA, AMD, Apple and the CPU")


def _row_use(i: Int, use: Int) -> Bool:
    """PROFILES[name]["inference"] / ["training"]."""
    if use == NP_USE_INFERENCE:
        return True
    return i == 0


def _strip(text: String) -> String:
    """Python's str.strip() for the whitespace a profile name can carry (ASCII whitespace and the separators
    \\x1c-\\x1f; DOUBT in the RESULT: Unicode spaces beyond them are not stripped)."""
    var bytes = text.as_bytes()
    var first = 0
    var end = len(bytes)
    while first < end and _space(bytes[first]):
        first += 1
    while end > first and _space(bytes[end - 1]):
        end -= 1
    return String(text[byte=first:end])


@always_inline
def _space(b: UInt8) -> Bool:
    return b == 32 or (b >= 9 and b <= 13) or (b >= 28 and b <= 31)


def np_canonical(name: String, what: String) raises -> String:
    """`_canonical(name, what)` for a str `name` (a non-str is refused by the function's schema kind texts in the same
    words): the stripped name when registered; a rejected one with its measured reason; else the registered list."""
    var key = _strip(name)
    if _profile_index(key) >= 0:
        return key
    var reason = _rejected_reason(key)
    if reason.byte_length() > 0:
        raise Error("ValueError: mojolearn: " + what + "=" + schema_repr_text(name) + " is not offered: " + reason
            + ". Registered: " + _registered())
    raise Error("ValueError: mojolearn: " + what + "=" + schema_repr_text(name)
        + " is not a registered numeric profile; registered: " + _registered())


def np_use(use: String) raises -> Int:
    """`_use(use)` for a str `use`: its index in USES, else Python's words (a non-str `use` is refused by the
    schema's kind texts with the same words)."""
    if use == "inference":
        return NP_USE_INFERENCE
    if use == "training":
        return NP_USE_TRAINING
    raise Error("ValueError: mojolearn: use must be one of " + String(_USES_REPR) + ", got " + schema_repr_text(use))


def np_available(key: String, what: String, use: Int) raises -> String:
    """`_available(key, what, use)`: `key` (registered) when its row passed for `use`, else Python's refusal."""
    var i = _profile_index(key)
    if not _row_use(i, use):
        var use_name = String("training") if use == NP_USE_TRAINING else String("inference")
        var other = String("inference") if use == NP_USE_TRAINING else String("training")
        var also = String("")
        if _row_use(i, 1 - use):
            also = " It is available for " + other + "."
        raise Error("NotImplementedError: mojolearn: " + what + "=" + schema_repr_text(key) + " is registered ("
            + _row_note(i) + ") and is refused for " + use_name + "; it is never replaced by "
            + schema_repr_text(String(NP_BASELINE)) + " silently." + also + " Use numeric_profile="
            + schema_repr_text(String(NP_BASELINE)) + ".")
    return key


# ---- the process defaults (module note)


struct NumericProfileDefaults(Defaultable, Movable):
    """The inference and training defaults of the process ("" until first read or set)."""
    var inference: String
    var training: String

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.inference = String("")
        self.training = String("")


comptime _DEFAULTS = SharedSlot[NumericProfileDefaults, "MojolearnNumericProfileDefaultsV1", 1]


def np_default(use: Int) raises -> String:
    """`_default(use)`: the process default for `use`, set at its first read (module note)."""
    var slot = _DEFAULTS.get_or_create_ptr()
    if use == NP_USE_TRAINING:
        if slot[].training.byte_length() == 0:
            slot[].training = String(NP_TRAINING_DEFAULT)
        return slot[].training.copy()
    if slot[].inference.byte_length() == 0:
        var value = String(NP_DEFAULT)
        var env = _strip(getenv(String(NP_ENV)))
        if env.byte_length() > 0:
            var what = String(NP_ENV)
            value = np_available(np_canonical(env, what), what, NP_USE_INFERENCE)
        slot[].inference = value^
    return slot[].inference.copy()


def np_set_default(name: String, use: Int) raises -> String:
    """`set_default` (numeric_profile_operation): the previous default for `use` (read first, as Python reads it),
    then `name` checked (canonical, available for `use`) and stored. Returns the previous default."""
    var previous = np_default(use)
    var what = String("set_numeric_profile")
    var value = np_available(np_canonical(name, what), what, use)
    var slot = _DEFAULTS.get_or_create_ptr()
    if use == NP_USE_TRAINING:
        slot[].training = value^
    else:
        slot[].inference = value^
    return previous^


# ---- JSON (the C function surface returns Python's value as JSON text: a str as a JSON string, None as null, a
# dict as an object in Python's key order, a tuple as an array)


def np_json_text(text: String) -> String:
    """`text` as a JSON string (UTF-8 kept; quote, backslash and control bytes escaped)."""
    var out = String('"')
    var bytes = text.as_bytes()
    var start = 0
    for i in range(len(bytes)):  # small-loop(the bytes of one short text)
        var b = bytes[i]
        if b == 34 or b == 92 or b < 32:
            out += String(text[byte=start:i])
            if b == 34:
                out += '\\"'
            elif b == 92:
                out += "\\\\"
            elif b == 10:
                out += "\\n"
            elif b == 9:
                out += "\\t"
            elif b == 13:
                out += "\\r"
            else:
                var hex = String("0123456789abcdef")
                out += "\\u00" + String(hex[byte=Int(b >> 4):Int(b >> 4) + 1]) + String(hex[byte=Int(b & 15):Int(b & 15) + 1])
            start = i + 1
    out += String(text[byte=start:len(bytes)])
    out += '"'
    return out^


def _bool(value: Bool) -> String:
    return String("true") if value else String("false")


def _measured_row(vendor: String) -> String:
    """MEASURED["fixed15_v1"][vendor] as a JSON object, "" when not measured."""
    var over0: Float64
    var over1: Float64
    var box: String
    var what: String
    var source: String
    if vendor == "cuda":
        over0 = 0.34
        over1 = 0.68
        box = "RTX 4090 (0.34 to 0.40) and H100 NVL (0.64 to 0.68)"
        what = ("SmolLM2-360M, CausalLM.forward, prefill of 512 tokens at B=1, the whole model (decode per token "
            + "0.30 to 0.48)")
        source = "lane/lowbit-blocks (f), jobs nvc2-0020 and nvc3-0038"
    elif vendor == "hip":
        over0 = 0.85
        over1 = 0.89
        box = "MI325X"
        what = ("SmolLM2-360M, CausalLM.forward, prefill of 512 tokens at B=1, the whole model (decode per token "
            + "0.63 to 0.65)")
        source = "lane/lowbit-blocks (f), steward job 1790660933293"
    elif vendor == "metal":
        over0 = 3.40
        over1 = 3.65
        box = "M3 Ultra (3.40 to 3.65) and M2 Pro (3.44 to 3.57)"
        what = ("the complete 15-bit inference GEMM call at SmolLM2-360M's four 512-token rows (qkv, mlp_up, "
            + "mlp_down, lm_head), the plan this release dispatches on Apple; the whole model was not timed on Apple")
        source = "lane/lowbit-apple-tuned job 1 (19ad540d3), bench/results/lowbit_apple_tuned/job1_19ad540d3"
    else:
        return String("")
    return ("{\"over\": [" + schema_float_repr(over0) + ", " + schema_float_repr(over1) + "], \"box\": "
        + np_json_text(box) + ", \"what\": " + np_json_text(what) + ", \"source\": " + np_json_text(source) + "}")


def _measured_all(i: Int) -> String:
    """MEASURED.get(name, {}) as a JSON object, in MEASURED's vendor order."""
    if i != 1:
        return String("{}")
    return ("{\"cuda\": " + _measured_row(String("cuda")) + ", \"hip\": " + _measured_row(String("hip"))
        + ", \"metal\": " + _measured_row(String("metal")) + "}")


def np_measured_json(profile: String, vendor_given: Bool, vendor: String) raises -> String:
    """`measured(profile, vendor)`: every measured vendor's row (vendor None), one vendor's row, or null."""
    var key = np_canonical(profile, String("numeric_profile"))
    var i = _profile_index(key)
    if not vendor_given:
        return _measured_all(i)
    if i != 1:
        return String("null")
    var row = _measured_row(vendor)
    if row.byte_length() == 0:
        return String("null")
    return row^


def np_profiles_json() -> String:
    """`profiles()`: one record per registered profile, the baseline first, in Python's key order (name, default,
    training_default, the row's keys, measured)."""
    var out = String("[")
    for i in range(_PROFILE_COUNT):  # small-loop(the two registered profiles)
        var name = _profile_name(i)
        if i > 0:
            out += ", "
        out += "{\"name\": " + np_json_text(name)
        out += ", \"default\": " + _bool(name == NP_DEFAULT)
        out += ", \"training_default\": " + _bool(name == NP_TRAINING_DEFAULT)
        if i == 0:
            out += (", \"status\": \"baseline\", \"products\": {\"projections\": \"mojolearn.identical.gemm.fp32.v1\", "
                + "\"attention\": \"mojolearn.identical.gemm.fp32.v1\"}, \"inference\": true, \"training\": true, "
                + "\"computes\": null, \"default_for\": null, \"quality\": {}, \"quality_note\": "
                + np_json_text(String("the baseline every other profile is measured against")))
        else:
            out += (", \"status\": \"experimental\", \"products\": {\"projections\": "
                + "\"mojolearn.identical.gemm.int15i64.v1\", \"attention\": \"mojolearn.identical.gemm.int15i64.v1\"}, "
                + "\"inference\": true, \"training\": false, \"computes\": [\"transformer\", \"transformer_block\"], "
                + "\"default_for\": [\"transformer\"], \"quality\": {\"enwik8, last 1 MB\": " + schema_float_repr(0.000006)
                + ", \"pile_github\": " + schema_float_repr(0.000033) + "}, \"quality_note\": "
                + np_json_text(String("SmolLM2-360M through CausalLM, the whole model computing under the profile "
                    + "against the same model under fp32_v1, 2026-09-29 (lane/lowbit-blocks (e), nvc2-0019; intervals "
                    + "-0.0044% to +0.0055% and -0.0010% to +0.0076%); training and a task evaluation are owed")))
        out += ", \"note\": " + np_json_text(_row_note(i))
        out += ", \"measured\": " + _measured_all(i) + "}"
    out += "]"
    return out^
