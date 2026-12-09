# SPDX-License-Identifier: Apache-2.0
"""THE NUMERIC PROFILE REGISTRY IN CORE (lane P3-F9, 2026-12-06; made the ONE source by lane AUDIT-P3-F9): the four
public profile functions of `mojolearn` (`numeric_profile`, `set_numeric_profile`, `numeric_profiles`,
`numeric_profile_measured`; bindings/mojolearn/_numeric_profile.py `default_profile`, `set_default_profile`,
`profiles`, `measured`) as core data and core functions, with the Python package's defaults and refusal texts (their
native body: bindings/numeric_profile_native_door.mojo `_canonical`, `_use`, `_available`, `_default`, `_profiles`,
`numeric_profile_operation` "measured" / "set_default"), so a C caller (and every generated adapter) reads and sets
the same registry.

THE DATA is _numeric_profile.py's PROFILES, REJECTED, MEASURED, BASELINE, DEFAULT, TRAINING_DEFAULT, ENV, USES and
FAMILIES, written here ONCE, as TYPED ROWS (the accessors below: every column the Python door reads, not only the JSON
text a C caller gets), so this file is the registry's source and the Python door can read it instead of its own dicts.
The JSON answers are built from the same accessors (one body). Until the Python pass (spec 7.4) the Python module
still holds its own dicts; that pass deletes them and switches the door to these accessors, line by line as
~/mojolearn-evidence/briefs-20261206/audit-p3-f9-RESULT.md "THE PYTHON-PASS CHANGE" gives it. A row changed before
then is changed here first and the Python dict follows (RUN OWED there: the drift check).

THE PROCESS DEFAULTS (Q8 of docs/plans/C_LIBRARY_PASS3_SPEC.md, answered here as a CORE default: the transformer models'
inference profile is resolved in core when the neural surface reaches C, so the default it reads lives in core): one
named process slot `MojolearnNumericProfileDefaultsV2` holding the inference and training defaults, each set at its first
read (inference: MOJOLEARN_NUMERIC_PROFILE when set, checked as Python checks it, else DEFAULT; training:
TRAINING_DEFAULT) or by `set_numeric_profile`. Every core library of the process (CPU and GPU columns) shares it, as the
Python process default is one per process. The Python package keeps its own `_defaults` dict until the Python pass
(which reads and writes this slot through `np_default` / `np_set_default`: the slot is named, so the Python images and
the C libraries of one process then share ONE default).
Not locked: the function surface is one call at a time per process (capi/mojolearn_core.h THREADS, FUNCTIONS).

Cost: a profile name is compared against two rows; the JSON texts are a few hundred bytes, built per call. These
functions are asked once per model or once per process, never inside a loop. Serial by nature.
"""
from std.os import getenv
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.member_schema_text import schema_repr_text, schema_float_repr, schema_float_g

comptime NP_BASELINE = "fp32_v1"
comptime NP_DEFAULT = "fixed15_v1"
comptime NP_TRAINING_DEFAULT = "fp32_v1"
comptime NP_ENV = "MOJOLEARN_NUMERIC_PROFILE"
comptime NP_STATE_KEY = "numeric_profile"
comptime NP_USE_INFERENCE = 0
comptime NP_USE_TRAINING = 1
#: Python's repr of USES, for the use refusal.
comptime NP_USES_REPR = "('inference', 'training')"
#: Python's repr of FAMILIES, for the family refusal (the door's `_family`).
comptime NP_FAMILIES_REPR = "('transformer', 'mamba1', 'mamba2', 'transformer_block')"
comptime NP_N_PROFILES = 2
comptime NP_N_FAMILIES = 4
comptime NP_FAMILY_TRANSFORMER = 0
comptime NP_FAMILY_MAMBA1 = 1
comptime NP_FAMILY_MAMBA2 = 2
comptime NP_FAMILY_TRANSFORMER_BLOCK = 3
#: MEASURED's vendors, in its key order.
comptime NP_N_MEASURED_VENDORS = 3


# ---- the rows (PROFILES, in their order: the baseline first)


def np_profile_name(i: Int) -> String:
    """The registered profiles, in PROFILES order (the baseline first)."""
    return String("fp32_v1") if i == 0 else String("fixed15_v1")


def np_profile_index(name: String) -> Int:
    """The row of registered profile `name`, -1 when it is not registered."""
    for i in range(NP_N_PROFILES):  # small-loop(the two registered profiles)
        if np_profile_name(i) == name:
            return i
    return -1


def np_registered() -> String:
    """`_registered`: the names joined by ", "."""
    var out = String("")
    for i in range(NP_N_PROFILES):  # small-loop(the two registered profiles)
        if i > 0:
            out += ", "
        out += np_profile_name(i)
    return out^


def np_rejected_reason(name: String) -> String:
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


def np_row_status(i: Int) -> String:
    """PROFILES[name]["status"]."""
    return String("baseline") if i == 0 else String("experimental")


def np_row_product(i: Int) -> String:
    """PROFILES[name]["products"]: the GEMM contract of both product families ("projections", "attention"; the two
    are the same in every row)."""
    return String("mojolearn.identical.gemm.fp32.v1") if i == 0 else String("mojolearn.identical.gemm.int15i64.v1")


def np_row_note(i: Int) -> String:
    """PROFILES[name]["note"]."""
    if i == 0:
        return String("the baseline: every family, every trainer; the default before 2026-09-29 and every identity "
            + "record made before then")
    return String("15-bit integer codes with one power-of-two scale per row, exact integer sums (the projections, the "
        + "head and Q.K^T; P.V stays on fp32.v1); the default inference profile of the transformer models; the same "
        + "bits on NVIDIA, AMD, Apple and the CPU")


def np_row_quality_note(i: Int) -> String:
    """PROFILES[name]["quality_note"]."""
    if i == 0:
        return String("the baseline every other profile is measured against")
    return String("SmolLM2-360M through CausalLM, the whole model computing under the profile against the same model "
        + "under fp32_v1, 2026-09-29 (lane/lowbit-blocks (e), nvc2-0019; intervals -0.0044% to +0.0055% and -0.0010% "
        + "to +0.0076%); training and a task evaluation are owed")


def np_row_quality_count(i: Int) -> Int:
    """len(PROFILES[name]["quality"])."""
    return 0 if i == 0 else 2


def np_row_quality_text(i: Int, k: Int) -> String:
    """The k-th key of PROFILES[name]["quality"] (the text measured)."""
    return String("enwik8, last 1 MB") if k == 0 else String("pile_github")


def np_row_quality_value(i: Int, k: Int) -> Float64:
    """The k-th value of PROFILES[name]["quality"] (relative change in held-out perplexity, a fraction)."""
    return 0.000006 if k == 0 else 0.000033


def np_row_use(i: Int, use: Int) -> Bool:
    """PROFILES[name]["inference"] / ["training"]."""
    if use == NP_USE_INFERENCE:
        return True
    return i == 0


def np_family_name(f: Int) -> String:
    """FAMILIES[f]."""
    if f == NP_FAMILY_TRANSFORMER:
        return String("transformer")
    if f == NP_FAMILY_MAMBA1:
        return String("mamba1")
    if f == NP_FAMILY_MAMBA2:
        return String("mamba2")
    return String("transformer_block")


def np_family_index(name: String) -> Int:
    """The index of `name` in FAMILIES, -1 when it is not one."""
    for f in range(NP_N_FAMILIES):  # small-loop(the four families)
        if np_family_name(f) == name:
            return f
    return -1


def np_row_computes_all(i: Int) -> Bool:
    """PROFILES[name]["computes"] is None (every family)."""
    return i == 0


def np_row_computes(i: Int, f: Int) -> Bool:
    """Family `f` computes under row `i` (`computes`: None is every family)."""
    if np_row_computes_all(i):
        return True
    return f == NP_FAMILY_TRANSFORMER or f == NP_FAMILY_TRANSFORMER_BLOCK


def np_row_default_for_all(i: Int) -> Bool:
    """PROFILES[name]["default_for"] is None."""
    return i == 0


def np_row_default_for(i: Int, f: Int) -> Bool:
    """Family `f` gets row `i` by default when it is the inference default (`default_for`: None is every family)."""
    if np_row_default_for_all(i):
        return True
    return f == NP_FAMILY_TRANSFORMER


def np_row_families_text(i: Int, computes: Bool) -> String:
    """The families of a row's `computes` (or `default_for`) joined by ", " (the door's refusal lists them so);
    "" for None."""
    var out = String("")
    for f in range(NP_N_FAMILIES):  # small-loop(the four families)
        var on = np_row_computes(i, f) if computes else np_row_default_for(i, f)
        if on:
            if out.byte_length() > 0:
                out += ", "
            out += np_family_name(f)
    return out^


# ---- MEASURED


struct NpMeasured(Copyable, Movable):
    """MEASURED[name][vendor]: `found` False when the vendor (or the profile) was not measured."""
    var found: Bool
    var over_low: Float64
    var over_high: Float64
    var box: String
    var what: String
    var source: String

    def __init__(out self, found: Bool, over_low: Float64, over_high: Float64, var box: String, var what: String,
                 var source: String):
        self.found = found
        self.over_low = over_low
        self.over_high = over_high
        self.box = box^
        self.what = what^
        self.source = source^


def np_measured_vendor(k: Int) -> String:
    """MEASURED's vendor keys, in its order (what `mojolearn.vendor()` answers)."""
    if k == 0:
        return String("cuda")
    if k == 1:
        return String("hip")
    return String("metal")


def np_measured(i: Int, vendor: String) -> NpMeasured:
    """MEASURED.get(name, {}).get(vendor) of row `i`."""
    if i == 1:
        if vendor == "cuda":
            return NpMeasured(True, 0.34, 0.68, String("RTX 4090 (0.34 to 0.40) and H100 NVL (0.64 to 0.68)"),
                String("SmolLM2-360M, CausalLM.forward, prefill of 512 tokens at B=1, the whole model (decode per token "
                    + "0.30 to 0.48)"),
                String("lane/lowbit-blocks (f), jobs nvc2-0020 and nvc3-0038"))
        if vendor == "hip":
            return NpMeasured(True, 0.85, 0.89, String("MI325X"),
                String("SmolLM2-360M, CausalLM.forward, prefill of 512 tokens at B=1, the whole model (decode per token "
                    + "0.63 to 0.65)"),
                String("lane/lowbit-blocks (f), steward job 1790660933293"))
        if vendor == "metal":
            return NpMeasured(True, 3.40, 3.65, String("M3 Ultra (3.40 to 3.65) and M2 Pro (3.44 to 3.57)"),
                String("the complete 15-bit inference GEMM call at SmolLM2-360M's four 512-token rows (qkv, mlp_up, "
                    + "mlp_down, lm_head), the plan this release dispatches on Apple; the whole model was not timed on "
                    + "Apple"),
                String("lane/lowbit-apple-tuned job 1 (19ad540d3), bench/results/lowbit_apple_tuned/job1_19ad540d3"))
    return NpMeasured(False, 0.0, 0.0, String(""), String(""), String(""))


# ---- the checks (the door's `_canonical`, `_use`, `_available`, `_family`)


@always_inline
def _ascii_space(b: UInt8) -> Bool:
    """The one-byte characters str.isspace() accepts: \\t \\n \\v \\f \\r, \\x1c-\\x1f and the space."""
    return b == 32 or (b >= 9 and b <= 13) or (b >= 28 and b <= 31)


def _space_width_at(bytes: Span[UInt8, _], at: Int, end: Int) -> Int:
    """The byte width of the str.isspace() character that starts at `at` (before `end`), 0 when none: the ASCII ones,
    U+0085 and U+00A0 (C2 85, C2 A0), U+1680 (E1 9A 80), U+2000..U+200A, U+2028, U+2029, U+202F (E2 80 xx), U+205F
    (E2 81 9F) and U+3000 (E3 80 80): every code point Python's str.strip() removes."""
    var b0 = bytes[at]
    if _ascii_space(b0):
        return 1
    if b0 == 0xC2 and at + 1 < end:
        var b1 = bytes[at + 1]
        return 2 if (b1 == 0x85 or b1 == 0xA0) else 0
    if at + 2 >= end:
        return 0
    var b1 = bytes[at + 1]
    var b2 = bytes[at + 2]
    if b0 == 0xE1:
        return 3 if (b1 == 0x9A and b2 == 0x80) else 0
    if b0 == 0xE2 and b1 == 0x80:
        return 3 if ((b2 >= 0x80 and b2 <= 0x8A) or b2 == 0xA8 or b2 == 0xA9 or b2 == 0xAF) else 0
    if b0 == 0xE2 and b1 == 0x81:
        return 3 if b2 == 0x9F else 0
    if b0 == 0xE3:
        return 3 if (b1 == 0x80 and b2 == 0x80) else 0
    return 0


def np_strip(text: String) -> String:
    """Python's str.strip() (no argument) of `text`: every str.isspace() character removed from both ends (UTF-8:
    a trailing character is recognised by its lead byte 1, 2 or 3 bytes from the end, which UTF-8 fixes)."""
    var bytes = text.as_bytes()
    var first = 0
    var end = len(bytes)
    while first < end:  # small-loop(the leading spaces of one short text)
        var w = _space_width_at(bytes, first, end)
        if w == 0:
            break
        first += w
    while end > first:  # small-loop(the trailing spaces of one short text)
        var w = 0
        for back in range(1, 4):  # small-loop(a character is 1 to 3 bytes here)
            if end - back >= first and _space_width_at(bytes, end - back, end) == back:
                w = back
                break
        if w == 0:
            break
        end -= w
    return String(text[byte=first:end])


def np_canonical(name: String, what: String) raises -> String:
    """`_canonical(name, what)` for a str `name` (a non-str is refused by the function's schema kind texts in the same
    words): the stripped name when registered; a rejected one with its measured reason; else the registered list."""
    var key = np_strip(name)
    if np_profile_index(key) >= 0:
        return key
    var reason = np_rejected_reason(key)
    if reason.byte_length() > 0:
        raise Error("ValueError: mojolearn: " + what + "=" + schema_repr_text(name) + " is not offered: " + reason
            + ". Registered: " + np_registered())
    raise Error("ValueError: mojolearn: " + what + "=" + schema_repr_text(name)
        + " is not a registered numeric profile; registered: " + np_registered())


def np_use(use: String) raises -> Int:
    """`_use(use)` for a str `use`: its index in USES, else Python's words (a non-str `use` is refused by the
    schema's kind texts with the same words)."""
    if use == "inference":
        return NP_USE_INFERENCE
    if use == "training":
        return NP_USE_TRAINING
    raise Error("ValueError: mojolearn: use must be one of " + String(NP_USES_REPR) + ", got " + schema_repr_text(use))


def np_family(family: String) raises -> Int:
    """`_family(family)` for a str `family`: its index in FAMILIES, else Python's words."""
    var f = np_family_index(family)
    if f < 0:
        raise Error("ValueError: mojolearn: family must be one of " + String(NP_FAMILIES_REPR) + " or None, got "
            + schema_repr_text(family))
    return f


def np_available(key: String, what: String, use: Int) raises -> String:
    """`_available(key, what, use)`: `key` (registered) when its row passed for `use`, else Python's refusal."""
    var i = np_profile_index(key)
    if not np_row_use(i, use):
        var use_name = String("training") if use == NP_USE_TRAINING else String("inference")
        var other = String("inference") if use == NP_USE_TRAINING else String("training")
        var also = String("")
        if np_row_use(i, 1 - use):
            also = " It is available for " + other + "."
        raise Error("NotImplementedError: mojolearn: " + what + "=" + schema_repr_text(key) + " is registered ("
            + np_row_note(i) + ") and is refused for " + use_name + "; it is never replaced by "
            + schema_repr_text(String(NP_BASELINE)) + " silently." + also + " Use numeric_profile="
            + schema_repr_text(String(NP_BASELINE)) + ".")
    return key


# ---- the process defaults (module note)


struct NumericProfileDefaults(Defaultable, Movable):
    """The inference and training defaults of the process ("" until first read or set)."""
    var inference: String
    var training: String
    #: lane concurrency: word 0 guards both Strings (a read copies under it, a write replaces under it), so a read on
    #: one thread never copies a String another thread is replacing (a function marked GIL_FREE, or two adapters'
    #: threads, would otherwise race; one short critical section per read or set, never per element)
    var lock: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.inference = String("")
        self.training = String("")
        self.lock = List[Int64](length=1, fill=Int64(0))


# V2 (lane concurrency): the defaults gained their lock word; name and version move together.
comptime _DEFAULTS = SharedSlot[NumericProfileDefaults, "MojolearnNumericProfileDefaultsV2", 2]


def np_default(use: Int) raises -> String:
    """`_default(use)`: the process default for `use`, set at its first read (module note)."""
    var slot = _DEFAULTS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
    if use == NP_USE_TRAINING:
        shared_slot_lock(lock)
        if slot[].training.byte_length() == 0:
            slot[].training = String(NP_TRAINING_DEFAULT)
        var training = slot[].training.copy()
        shared_slot_unlock(lock)
        return training^
    # the first inference read builds its value (the environment, a check that may raise) outside the lock
    shared_slot_lock(lock)
    var have = slot[].inference.copy()
    shared_slot_unlock(lock)
    if have.byte_length() > 0:
        return have^
    var value = String(NP_DEFAULT)
    var env = np_strip(getenv(String(NP_ENV)))
    if env.byte_length() > 0:
        var what = String(NP_ENV)
        value = np_available(np_canonical(env, what), what, NP_USE_INFERENCE)
    shared_slot_lock(lock)
    if slot[].inference.byte_length() == 0:
        slot[].inference = value^
    var inference = slot[].inference.copy()
    shared_slot_unlock(lock)
    return inference^


def np_set_default(name: String, use: Int) raises -> String:
    """`set_default` (numeric_profile_operation): the previous default for `use` (read first, as Python reads it),
    then `name` checked (canonical, available for `use`) and stored. Returns the previous default."""
    var previous = np_default(use)
    var what = String("set_numeric_profile")
    var value = np_available(np_canonical(name, what), what, use)
    var slot = _DEFAULTS.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
    shared_slot_lock(lock)
    if use == NP_USE_TRAINING:
        slot[].training = value^
    else:
        slot[].inference = value^
    shared_slot_unlock(lock)
    return previous^


# ---- THE SPEED WARNING (lane old-python-core r2 F9; the old package's bindings/mojolearn/_numeric_profile.py:258
# NumericProfileSpeedWarning and :314 `_warn_if_slow_here`, its body bindings/numeric_profile_native_door.mojo:454-497
# `_warn_if_slow`, called by `_resolve` :545-559 for every profile a model's spec names other than the baseline):
# ONCE PER (profile, vendor) PER PROCESS, a model made under a profile MEASURED slower than the baseline on the vendor
# it runs on (MEASURED's `over` low end above 1) is told so. The core decides it when the model is made
# (transformer/causal_member.mojo `_speed_notices`) and the state's construction carries the warning
# (core/member_notices.mojo MEMBER_NOTICE_NUMERIC_SPEED, MEMBER_NOTICE_CATEGORY_NUMERIC_SPEED). The once-per-process
# record is one named process slot, as the defaults above (every core library of the process shares it: the old
# `_warned` set was one per process), guarded by its lock word. Cost: once per model construction, two compares per
# non-baseline profile; nothing per call or per token.


struct NumericProfileWarned(Defaultable, Movable):
    """The (profile, vendor) pairs warned in this process: `warned[i * NP_N_MEASURED_VENDORS + k]`."""
    var warned: List[Bool]
    #: word 0 guards `warned` (a test-and-set under it: two threads making models never both warn)
    var lock: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.warned = List[Bool](length=NP_N_PROFILES * NP_N_MEASURED_VENDORS, fill=False)
        self.lock = List[Int64](length=1, fill=Int64(0))


comptime _WARNED = SharedSlot[NumericProfileWarned, "MojolearnNumericProfileWarnedV1", 1]


def _spec_names(spec: String, name: String) -> Bool:
    """True when the canonical spec `spec` (a profile name, or Python's repr of a per-part dict:
    core/numeric_profile_spec.mojo) names profile `name`: the door's `_used(spec)` membership (the preset and every
    part's profile)."""
    if spec == name:
        return True
    return spec.startswith("{") and ("'" + name + "'") in spec


def np_speed_notices(spec: String, vendor: String) raises -> List[Int]:
    """The speed warnings a model made under the canonical `spec` on `vendor` ('cuda', 'hip', 'metal'; any other word,
    the CPU library's 'cpu', has no MEASURED row: none) raises now: one word `i * NP_N_MEASURED_VENDORS + k` per
    profile row `i` the spec names (the baseline never) measured slower than the baseline on vendor `k` and not yet
    warned in this process; each is marked warned as it is returned (the door's `_warned.add`). Empty for every other
    model, the usual answer (no lock taken when no row is slower)."""
    var found = List[Int]()
    var k = -1
    for v in range(NP_N_MEASURED_VENDORS):  # small-loop(MEASURED's three vendors, once per model)
        if np_measured_vendor(v) == vendor:
            k = v
    if k < 0:
        return found^
    for i in range(1, NP_N_PROFILES):  # small-loop(the registered profiles but the baseline, once per model)
        var name = np_profile_name(i)
        if not _spec_names(spec, name):
            continue
        var row = np_measured(i, vendor)
        if not row.found or row.over_low <= 1.0:
            continue
        var slot = _WARNED.get_or_create_ptr()
        var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
        var at = i * NP_N_MEASURED_VENDORS + k
        shared_slot_lock(lock)
        var first = not slot[].warned[at]
        slot[].warned[at] = True
        shared_slot_unlock(lock)
        if first:
            found.append(at)
    return found^


def np_speed_text(word: Int) -> String:
    """The NumericProfileSpeedWarning of a `np_speed_notices` word, in the door's words (`_warn_if_slow` :481-487)."""
    var i = word // NP_N_MEASURED_VENDORS
    var vendor = np_measured_vendor(word % NP_N_MEASURED_VENDORS)
    var row = np_measured(i, vendor)
    var baseline = String(NP_BASELINE)
    return ("mojolearn: numeric profile " + schema_repr_text(np_profile_name(i)) + " was measured on " + row.box
            + " to take " + schema_float_g(row.over_low) + " to " + schema_float_g(row.over_high) + " times "
            + baseline + "'s time (" + row.what + "; " + row.source
            + "). Its bits are the same on every vendor; on this one it costs time. numeric_profile="
            + schema_repr_text(baseline) + " (or " + String(NP_ENV) + "=" + baseline
            + ") gives the previous arithmetic.")


# ---- JSON (the C function surface returns Python's value as JSON text: a str as a JSON string, None as null, a
# dict as an object in Python's key order, a tuple as an array), built from the rows above


def np_json_text(text: String) -> String:
    """`text` as a JSON string (UTF-8 kept; quote, backslash and control bytes escaped)."""
    var dst = String('"')
    var bytes = text.as_bytes()
    var start = 0
    for i in range(len(bytes)):  # small-loop(the bytes of one short text)
        var b = bytes[i]
        if b == 34 or b == 92 or b < 32:
            dst += String(text[byte=start:i])
            if b == 34:
                dst += '\\"'
            elif b == 92:
                dst += "\\\\"
            elif b == 10:
                dst += "\\n"
            elif b == 9:
                dst += "\\t"
            elif b == 13:
                dst += "\\r"
            else:
                var hex = String("0123456789abcdef")
                dst += "\\u00" + String(hex[byte=Int(b >> 4):Int(b >> 4) + 1]) + String(hex[byte=Int(b & 15):Int(b & 15) + 1])
            start = i + 1
    dst += String(text[byte=start:len(bytes)])
    dst += '"'
    return dst^


def _bool(value: Bool) -> String:
    return String("true") if value else String("false")


def _measured_row_json(row: NpMeasured) -> String:
    """One MEASURED row as a JSON object (key order over, box, what, source), "" when not measured."""
    if not row.found:
        return String("")
    return ("{\"over\": [" + schema_float_repr(row.over_low) + ", " + schema_float_repr(row.over_high) + "], \"box\": "
        + np_json_text(row.box) + ", \"what\": " + np_json_text(row.what) + ", \"source\": " + np_json_text(row.source)
        + "}")


def _measured_all(i: Int) -> String:
    """MEASURED.get(name, {}) as a JSON object, in MEASURED's vendor order."""
    var dst = String("{")
    for k in range(NP_N_MEASURED_VENDORS):  # small-loop(the three measured vendors)
        var vendor = np_measured_vendor(k)
        var row = _measured_row_json(np_measured(i, vendor))
        if row.byte_length() == 0:
            continue
        if dst.byte_length() > 1:
            dst += ", "
        dst += np_json_text(vendor) + ": " + row
    dst += "}"
    return dst^


def np_measured_json(profile: String, vendor_given: Bool, vendor: String) raises -> String:
    """`measured(profile, vendor)`: every measured vendor's row (vendor None), one vendor's row, or null."""
    var key = np_canonical(profile, String("numeric_profile"))
    var i = np_profile_index(key)
    if not vendor_given:
        return _measured_all(i)
    var row = _measured_row_json(np_measured(i, vendor))
    if row.byte_length() == 0:
        return String("null")
    return row^


def _families_json(i: Int, computes: Bool) -> String:
    """A row's `computes` / `default_for` as Python's tuple (a JSON array), null for None."""
    var every = np_row_computes_all(i) if computes else np_row_default_for_all(i)
    if every:
        return String("null")
    var dst = String("[")
    for f in range(NP_N_FAMILIES):  # small-loop(the four families)
        var on = np_row_computes(i, f) if computes else np_row_default_for(i, f)
        if on:
            if dst.byte_length() > 1:
                dst += ", "
            dst += np_json_text(np_family_name(f))
    dst += "]"
    return dst^


def np_profiles_json() -> String:
    """`profiles()`: one record per registered profile, the baseline first, in Python's key order (name, default,
    training_default, the row's keys: status, products, inference, training, computes, default_for, quality,
    quality_note, note; then measured)."""
    var dst = String("[")
    for i in range(NP_N_PROFILES):  # small-loop(the two registered profiles)
        var name = np_profile_name(i)
        if i > 0:
            dst += ", "
        dst += "{\"name\": " + np_json_text(name)
        dst += ", \"default\": " + _bool(name == NP_DEFAULT)
        dst += ", \"training_default\": " + _bool(name == NP_TRAINING_DEFAULT)
        dst += ", \"status\": " + np_json_text(np_row_status(i))
        var product = np_json_text(np_row_product(i))
        dst += ", \"products\": {\"projections\": " + product + ", \"attention\": " + product + "}"
        dst += ", \"inference\": " + _bool(np_row_use(i, NP_USE_INFERENCE))
        dst += ", \"training\": " + _bool(np_row_use(i, NP_USE_TRAINING))
        dst += ", \"computes\": " + _families_json(i, True)
        dst += ", \"default_for\": " + _families_json(i, False)
        dst += ", \"quality\": {"
        for k in range(np_row_quality_count(i)):  # small-loop(a row's measured texts)
            if k > 0:
                dst += ", "
            dst += np_json_text(np_row_quality_text(i, k)) + ": " + schema_float_repr(np_row_quality_value(i, k))
        dst += "}"
        dst += ", \"quality_note\": " + np_json_text(np_row_quality_note(i))
        dst += ", \"note\": " + np_json_text(np_row_note(i))
        dst += ", \"measured\": " + _measured_all(i) + "}"
    dst += "]"
    return dst^
