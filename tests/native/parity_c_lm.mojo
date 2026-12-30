# SPDX-License-Identifier: Apache-2.0
"""CausalLM GENERATION AND THE TOKENIZERS AT THE CORE'S BOUNDARY (lane checks-c, 2026-12-09, second run), from old
tests with no successor check (parity-audit-E, verdict MISSING; 216b2387dc: bindings/mojolearn/tests/<file>.py,
copies in ~/mojolearn-evidence/briefs-20261209/checks-c-work/old). The model is the tiny llama checkpoint of
capi/tests/smoke_p3lm3.h written by the check (parity_c_common2.mojo `lm_write_model`: config.json and
model.safetensors in a scratch directory it removes); `uniform` zeroes every non-norm weight so every logit is 0 and
greedy picks id 0 (the old `load_fixture(uniform=True)`). The CausalLM, its states and streams and the tokenizers are
the members of core/schema/lm_causal.json and lm_tokenizer.json made by name.

  check_counts             test_neural_coverage test_causal_lm_counts_refuse_str_and_bool (115)
  check_eos                test_resident_generation_contract test_resident_greedy_eos_stops_and_text_omits_eos (446)
                           and test_sampling_upload_reuse_preserves_integer_oracle_and_eos (447);
                           test_resident_sampling_policy test_candidate_eos_and_padding_match_host_policy (450)
  check_failed_read        test_resident_generation_contract test_resident_failure_publishes_completed_steps (445);
                           test_resident_sampling_policy test_candidate_failure_releases_lease (451)
  check_positions          test_resident_profile_contract test_default_profile_publishes_with_resident_state (448: the
                           state's positions; its layers' profile and cached_tokens are a PRODUCT GAP)
  check_checkpoint_policy  test_generation_route_controls test_checkpoint_sampling_policy_survives_route_changes (58)
  check_fingerprint        test_tokenizer_fingerprint (780, 779)
  check_tokenizer_devices  test_vdf2_tokmodel_device (938 941 940 939 937)
  check_bpe_devices        test_vdf_parallel_device (966 971 973)
  check_tokenizer_json_forms  (2026-12-16, no old test) the tokenizer.json forms of SmolLM2 / StarCoder (a Digits
                           step before the cut) and GPT-NeoX (added tokens inside the vocabulary, runs of spaces
                           marked special false), ids worked by hand, on the linked column

Sampled literal ids of the old fixture model are not carried over (another model); the rules they show are checked
(an EOS row padded with pad_token_id after its EOS, lengths per row, ids among the top_p candidates of a uniform
row). PRODUCT GAPS (checks-c-RESULT.md): a CausalLMState's layer attributes (arithmetic_profile, cached_tokens) have
no C reader (core/schema/lm_causal.json:194 CausalLMState: batch_size, max_tokens, positions, n_layers), so 448's
layer half and 449 (a state whose layer profile differs, refused "state arithmetic profile differs": no such text in
the core) are listed, not written. Light: a 260-id, one-layer model; serial.
"""
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, Failures, pb_new, pb_free, pb_new_refusal, pb_attr, pb_set_params, ResultArray
from native.parity_c_common import (
    Block, field_at, put_ints, put_handle, kw_int, kw_text, kw_bool, ints1, ints2, refused_with, accepted, call0,
    call0_refusal,
)
from native.parity_c_common2 import (
    scratch_dir, drop_dir, lm_write_model, lm_write_tokenizer_json, method_call, state_of, view_of, utf8_bytes,
    i64_bytes, i32_words, ids_block, text_of, text_field, attr_text, bytes_value, byte_tokens, JsonText, free_all,
    write_text, same_bytes, dict_value, RESULT_DTYPE_TEXT, LM_BYTE_LEVEL_CUT,
)
from native.parity_a_files import sha256_hex  # the check's own SHA-256 (was core/sha256.mojo, the library's code)
from mojo_api.values import MemberMatrix
from mojo_api.capi_extern import MEMBER_U8, MEMBER_I64, MEMBER_I32, MEMBER_F32, VENDOR_CPU
from mojo_api.capi_pack import core_column


def _column_host() raises -> Bool:
    """The LINKED library is the CPU column (mojolearn_core_column's vendor): was the compile-time
    MEMBER_ROUTE_COLUMN_HOST of a program that compiled the core in."""
    return core_column()[1] == VENDOR_CPU

comptime _GPU_ABSENT = "device='gpu' needs a GPU build of mojolearn"
comptime _BAD = "device must be 'gpu', 'cpu' or None"


# ---------------------------------------------------------------------------------------------------------- calls


def _model(directory: String, uniform: Bool) raises -> Int:
    """CausalLM.load(directory) of the tiny llama written there."""
    lm_write_model(directory, uniform)
    return pb_new(String("CausalLM.load"), kw_text("path", directory))


def _prompt(values: List[Int], rows: Int) -> Block:
    return ids_block(values, ints2(rows, len(values) // rows))


def _ids_field(fields: List[ResultArray], name: String) raises -> ResultArray:
    """The new ids under the name the method's schema declares: generate's `ids`, a stream's read's `value`."""
    var at = field_at(fields, name)
    require(at >= 0, "the call answered no " + name)
    return fields[at].copy()


def _generate(m: Int, prompt: List[Int], rows: Int, kw: Kw) raises -> ResultArray:
    var block = _prompt(prompt, rows)
    return _ids_field(method_call(m, String("generate"), MemberMatrix(), MemberMatrix(), kw, block, False), "ids")


def _call_refusal(m: Int, method: String, prompt: List[Int], rows: Int, kw: Kw, want_state: Bool) raises -> String:
    var block = _prompt(prompt, rows)
    try:
        var out = method_call(m, method, MemberMatrix(), MemberMatrix(), kw, block, want_state)
        if want_state:
            pb_free(state_of(out))
    except error:
        return String(error)
    return String("")


def _stream(m: Int, prompt: List[Int], rows: Int, kw: Kw) raises -> Int:
    var block = _prompt(prompt, rows)
    return state_of(method_call(m, String("stream"), MemberMatrix(), MemberMatrix(), kw, block, True))


def _read(stream: Int, n: Int) raises -> ResultArray:
    return _ids_field(call0(stream, String("read"), kw_int("max_tokens", n)), "value")


def _read_refusal(stream: Int, n: Int) raises -> String:
    return call0_refusal(stream, String("read"), kw_int("max_tokens", n))


def _info(stream: Int) raises -> JsonText:
    var fields = call0(stream, String("info"), Kw())
    require(len(fields) > 0, "info answered nothing")
    return JsonText(text_of(fields[0]))


def _new_tokens(n: Int, kw: Kw) -> Kw:
    var k = kw_int("max_new_tokens", n)
    for i in range(len(kw.keys)):  # small-loop(a few keywords)
        k.keys.append(kw.keys[i])
        k.values.append(kw.values[i].copy())
    return k^


def _same_ints(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a few ids)
        if a[i] != b[i]:
            return False
    return True


# ---------------------------------------------------------------------------------------------------------- generation


def check_counts() raises:
    """115: generate's count and its refusals; stream's; allocate_state's; a block's allocate_state."""
    var directory = scratch_dir(String("lm-counts"))
    var held = List[Int]()
    try:
        var m = _model(directory, True)
        held.append(m)
        var prompt: List[Int] = [33]
        var g = _generate(m, prompt, 1, kw_int("max_new_tokens", 2))
        require(g.rows == 1 and g.cols == 3, "generate(prompt, 2) is not (1, 3)")
        refused_with(_call_refusal(m, String("generate"), prompt, 1, kw_int("max_new_tokens", -1), False),
                     "max_new_tokens must be nonnegative", "generate(-1)")
        var bad_text = kw_text("max_new_tokens", "2")
        var bad_bool = kw_bool("max_new_tokens", True)
        refused_with(_call_refusal(m, String("generate"), prompt, 1, bad_text, False),
                     "max_new_tokens must be an integer", "generate('2')")
        refused_with(_call_refusal(m, String("generate"), prompt, 1, bad_bool, False),
                     "max_new_tokens must be an integer", "generate(True)")
        refused_with(_call_refusal(m, String("stream"), prompt, 1, bad_text, True),
                     "max_new_tokens must be an integer", "stream('2')")
        refused_with(_call_refusal(m, String("stream"), prompt, 1, bad_bool, True),
                     "max_new_tokens must be an integer", "stream(True)")
        var ak = kw_int("batch_size", 1)
        ak.put_int("max_tokens", 8)
        var none = Block()
        var st = state_of(method_call(m, String("allocate_state"), MemberMatrix(), MemberMatrix(), ak, none, True))
        held.append(st)
        require(Int(pb_attr(st, String("max_tokens"))[0]) == 8, "allocate_state(1, 8).max_tokens is not 8")
        var zero = kw_int("batch_size", 0)
        zero.put_int("max_tokens", 8)
        var nb = Block()
        var said = String("")
        try:
            pb_free(state_of(method_call(m, String("allocate_state"), MemberMatrix(), MemberMatrix(), zero, nb, True)))
        except error:
            said = String(error)
        refused_with(said, "batch_size and max_tokens must be positive", "allocate_state(0, 8)")
        var text_b = kw_text("batch_size", "1")
        text_b.put_int("max_tokens", 8)
        var tb = Block()
        said = String("")
        try:
            pb_free(state_of(method_call(m, String("allocate_state"), MemberMatrix(), MemberMatrix(), text_b, tb,
                                         True)))
        except error:
            said = String(error)
        refused_with(said, "batch_size and max_tokens must be integers", "allocate_state('1', 8)")
        # the model's block 0: its own allocate_state and its own words
        var bb = Block()
        var blk = state_of(method_call(m, String("blocks"), MemberMatrix(), MemberMatrix(), kw_int("index", 0), bb,
                                       True))
        held.append(blk)
        var bk = kw_int("batch_size", 1)
        bk.put_int("max_tokens", 8)
        var b2 = Block()
        var bs = state_of(method_call(blk, String("allocate_state"), MemberMatrix(), MemberMatrix(), bk, b2, True))
        held.append(bs)
        var btext = kw_text("batch_size", "1")
        btext.put_int("max_tokens", 8)
        var b3 = Block()
        said = String("")
        try:
            pb_free(state_of(method_call(blk, String("allocate_state"), MemberMatrix(), MemberMatrix(), btext, b3,
                                         True)))
        except error:
            said = String(error)
        refused_with(said, "batch_size and max_tokens require native integers", "block.allocate_state('1', 8)")
    finally:
        # states and blocks hold the model: freed first
        var order = List[Int]()
        for i in range(len(held) - 1, -1, -1):  # small-loop(a few states, the model last)
            order.append(held[i])
        free_all(order)
        drop_dir(directory)


def _byte_tokenizer() raises -> Int:
    """models.Tokenizer([bytes([i]) for i in range(256)], [], pattern='gpt2')."""
    var kw = Kw()
    kw.keys.append("tokens")
    kw.values.append(bytes_value(byte_tokens()))
    kw.keys.append("merges")
    kw.values.append(bytes_value(List[List[UInt8]]()))
    kw.put_text("pattern", "gpt2")
    return pb_new(String("Tokenizer"), kw)


def check_eos() raises:
    """446 (greedy, eos an int or a list), 447 and 450 (sampled: the EOS row padded with pad_token_id)."""
    var directory = scratch_dir(String("lm-eos"))
    var held = List[Int]()
    try:
        var m = _model(directory, True)
        held.append(m)
        var tok = _byte_tokenizer()
        held.append(tok)
        var prompt: List[Int] = [33, 34]
        for which in range(2):  # small-loop(eos 0, eos [0, 7])
            var kw = Kw()
            if which == 0:
                kw.put_int("eos_token_id", 0)
            else:
                put_ints(kw, "eos_token_id", ints2(0, 7))
            kw.put_int("pad_token_id", 9)
            var s = _stream(m, prompt, 2, _new_tokens(8, kw))
            try:
                var r = _read(s, 8)
                require(r.rows == 2 and r.cols == 1 and _same_ints(i32_words(r.data), ints2(0, 0)),
                        "a greedy stream with eos 0 did not stop at [[0], [0]]")
                var info = _info(s)
                require(info.is_true(String("done")) and info.int_of(String("generated_tokens")) == 1
                        and _same_ints(info.ints_of(String("lengths")), ints2(1, 1)) and info.is_true(String("usable")),
                        "info() after the eos is not {done, 1, [1, 1], usable}")
                var later = _read(s, 1)
                require(later.rows == 2 and later.cols == 0, "a read after the eos is not (2, 0)")
            finally:
                pb_free(s)
            var tk = kw_text("text", "!")
            tk.put_int("max_new_tokens", 8)
            put_handle(tk, "tokenizer", tok)
            if which == 0:
                tk.put_int("eos_token_id", 0)
            else:
                put_ints(tk, "eos_token_id", ints2(0, 7))
            var nb = Block()
            var text = text_field(method_call(m, String("generate_text"), MemberMatrix(), MemberMatrix(), tk, nb,
                                              False), String("text"))
            require(text.byte_length() == 0, "generate_text omitting the eos is not ''")
        # 447 / 450: sampled with eos 3 and pad 9 over a uniform row of 260 ids, every one a top-k candidate by its tie:
        # top_p 0.0134 of 260 equal weights is 3.48, so the nucleus is the ids 0 .. 3
        var sk = kw_bool("do_sample", True)
        sk.put_int("seed", 0)
        sk.put_float("top_p", 0.0134)
        sk.put_int("eos_token_id", 3)
        sk.put_int("pad_token_id", 9)
        var one: List[Int] = [33, 34]
        var s2 = _stream(m, one, 2, _new_tokens(8, sk))
        try:
            var r = _read(s2, 20)
            var ids = i32_words(r.data)
            var lengths = _info(s2).ints_of(String("lengths"))
            require(len(lengths) == 2, "a sampled stream's lengths are not two rows")
            for row in range(2):  # small-loop(2 rows)
                var stopped = -1
                for c in range(r.cols):  # small-loop(a row's ids)
                    var v = ids[row * r.cols + c]
                    if stopped >= 0:
                        require(v == 9, "row " + String(row) + " is not padded with pad_token_id after its eos")
                    else:
                        require(v >= 0 and v <= 3, "row " + String(row) + " sampled id " + String(v) + " outside top_p")
                        if v == 3:
                            stopped = c
                var want_len = stopped + 1 if stopped >= 0 else r.cols
                require(lengths[row] == want_len, "row " + String(row) + "'s length is not its eos position + 1")
        finally:
            pb_free(s2)
    finally:
        free_all(held)
        drop_dir(directory)


def check_failed_read() raises:
    """445 (greedy) and 451 (sampled): a stream failing at max_positions keeps its completed tokens, refuses later
    reads, and a new stream works after the limit is restored."""
    var directory = scratch_dir(String("lm-failed"))
    var m = 0
    try:
        m = _model(directory, True)
        var prompt: List[Int] = [33, 34]
        for which in range(2):  # small-loop(greedy, sampled)
            var kw = Kw()
            if which == 1:
                kw.put_bool("do_sample", True)
                kw.put_int("seed", 0)
                kw.put_int("top_k", 4)
            var s = _stream(m, prompt, 1, _new_tokens(5, kw))
            try:
                pb_set_params(m, kw_int("max_positions", 3))
                refused_with(_read_refusal(s, 5), "exceeds max_positions", "a read past max_positions")
                var info = _info(s)
                require(not info.is_true(String("done")) and info.int_of(String("generated_tokens")) == 2
                        and _same_ints(info.ints_of(String("lengths")), ints1(2)) and not info.is_true(String("usable")),
                        "info() after the failure is not {done False, 2, [2], usable False}")
                refused_with(_read_refusal(s, 1), "lost after a failed call", "a read after the failure")
            finally:
                pb_free(s)
            pb_set_params(m, kw_int("max_positions", 64))
            var again = _stream(m, prompt, 1, _new_tokens(2, Kw()))
            try:
                var r = _read(again, 2)
                if which == 0:
                    require(_same_ints(i32_words(r.data), ints2(0, 0)), "a new stream after the failure is not [[0, 0]]")
                else:
                    require(r.cols == 2, "a new stream after the failure did not read 2 ids")
            finally:
                pb_free(again)
    finally:
        if m != 0:
            pb_free(m)
        drop_dir(directory)


def check_positions() raises:
    """448: the state's positions after forward of 2 then 1 tokens (the layers' arithmetic_profile and cached_tokens
    have no C reader: PRODUCT GAP)."""
    var directory = scratch_dir(String("lm-positions"))
    var m = 0
    var st = 0
    try:
        m = _model(directory, True)
        var ak = kw_int("batch_size", 1)
        ak.put_int("max_tokens", 5)
        var nb = Block()
        st = state_of(method_call(m, String("allocate_state"), MemberMatrix(), MemberMatrix(), ak, nb, True))
        var fk = Kw()
        put_handle(fk, "state", st)
        var p1: List[Int] = [1, 3]
        var b1 = _prompt(p1, 1)
        _ = method_call(m, String("forward"), MemberMatrix(), MemberMatrix(), fk, b1, False)
        require(Int(pb_attr(st, String("positions"))[0]) == 2, "positions after forward of 2 tokens is not 2")
        var b2 = _prompt(ints1(4), 1)
        _ = method_call(m, String("forward"), MemberMatrix(), MemberMatrix(), fk, b2, False)
        require(Int(pb_attr(st, String("positions"))[0]) == 3, "positions after one more token is not 3")
    finally:
        if st != 0:
            pb_free(st)
        if m != 0:
            pb_free(m)
        drop_dir(directory)


def _checkpoint_block(fields: List[ResultArray]) -> Block:
    """A stream's state_dict handed back as resume_generation's named block: every field by its name, a text one as
    its UTF-8 bytes (the checkpoint's dtypes U8, I32, I64, F32)."""
    var block = Block()
    for i in range(len(fields)):  # small-loop(a checkpoint's fields: a dozen)
        ref f = fields[i]
        if f.name.startswith("@"):
            continue
        if f.dtype == RESULT_DTYPE_TEXT:
            var b = utf8_bytes(text_of(f))
            block.raw(b, MEMBER_U8, ints1(len(b)))
        else:
            var shape = List[Int]()
            if f.rank >= 1:
                shape.append(f.rows)
            if f.rank >= 2:
                shape.append(f.cols)
            block.raw(f.data, f.dtype, shape)
        block.name_last(f.name)
    return block^


def check_checkpoint_policy() raises:
    """58: a sampled stream's checkpoint (v1: the default policy) resumes to the uninterrupted ids."""
    var directory = scratch_dir(String("lm-policy"))
    var held = List[Int]()
    var m = 0
    try:
        m = _model(directory, False)
        var kw = kw_bool("do_sample", True)
        kw.put_int("seed", 41)
        kw.put_float("temperature", 0.8)
        kw.put_int("top_k", 17)
        kw.put_float("top_p", 0.83)
        var prompt: List[Int] = [1, 3, 2, 4]
        var whole = _stream(m, prompt, 2, _new_tokens(6, kw))
        held.append(whole)
        var expected = i32_words(_read(whole, 6).data)
        var part = _stream(m, prompt, 2, _new_tokens(6, kw))
        held.append(part)
        var prefix = _read(part, 2)
        var ck = call0(part, String("state_dict"), Kw())
        # Every stream picks with the one FP32 policy (transformer/generation_sampling_f32.mojo), so every checkpoint
        # is v2 and names that policy (transformer/causal_lm_core.mojo causal_stream_snapshot).
        require(text_field(ck, String("schema")) == "mojolearn.generation.v2",
                "a sampled stream's checkpoint schema is not mojolearn.generation.v2")
        require(text_field(ck, String("sampling_policy")) == "mojolearn.sampling.fp32-tiled.v1",
                "a sampled stream's checkpoint does not name the FP32 tiled sampling policy")
        var block = _checkpoint_block(ck)
        var resumed = state_of(method_call(m, String("resume_generation"), MemberMatrix(), MemberMatrix(), Kw(), block,
                                           True))
        held.append(resumed)
        var tail = _read(resumed, 4)
        var p = i32_words(prefix.data)
        var t = i32_words(tail.data)
        require(prefix.rows == 2 and tail.rows == 2 and prefix.cols == 2 and tail.cols == 4,
                "the prefix and the resumed tail are not (2, 2) and (2, 4)")
        for row in range(2):  # small-loop(2 rows)
            for c in range(6):  # small-loop(6 ids)
                var got = p[row * 2 + c] if c < 2 else t[row * 4 + c - 2]
                require(got == expected[row * 6 + c], "the resumed stream differs at row " + String(row) + " id "
                        + String(c))
    finally:
        free_all(held)  # the streams hold the model: freed first
        if m != 0:
            pb_free(m)
        drop_dir(directory)


# ---------------------------------------------------------------------------------------------------------- tokenizers


def _fingerprint_reference(normalizer: String) -> String:
    """sha256(b''.join(b'1:' + bytes([i]) for i in range(256)) + b'gpt2\\n<normalizer>\\n<version>\\n()\\n()\\n')."""
    var msg = List[UInt8]()
    for i in range(256):  # small-loop(256 tokens)
        msg.append(UInt8(ord("1")))
        msg.append(UInt8(ord(":")))
        msg.append(UInt8(i))
    var tail = String("gpt2\nNone\n16.0.0\n()\n()\n")
    if normalizer == "NFC":
        tail = String("gpt2\nNFC\n16.0.0/normalizer:16.0.0\n()\n()\n")
    for c in tail.as_bytes():  # small-loop(the tail's bytes)
        msg.append(c)
    return sha256_hex(msg)


def check_fingerprint() raises:
    """780: fingerprint_ without normalization and the 'hello' round trip; 779: NFC's fingerprint carries the
    normalizer's version and differs (the host-version fingerprints are GONE: the core's tables are pinned)."""
    var plain = _byte_tokenizer()
    var nfc = 0
    try:
        var plain_fp = attr_text(plain, String("fingerprint_"))
        require(plain_fp == _fingerprint_reference(String("None")),
                "fingerprint_ is not SHA-256 of the rank stream and gpt2/None/16.0.0/()/(): got " + plain_fp
                + ", want " + _fingerprint_reference(String("None")))
        var ids = call0(plain, String("encode"), kw_text("text", "hello"))
        var at = field_at(ids, String("ids"))
        require(at >= 0, "encode answered no ids")
        var block = Block()
        var n_ids = len(ids[at].data) // 8 if ids[at].dtype == MEMBER_I64 else len(ids[at].data) // 4
        block.raw(ids[at].data, ids[at].dtype, ints1(n_ids))
        var back = method_call(plain, String("decode"), MemberMatrix(), MemberMatrix(), Kw(), block, False)
        require(text_field(back, String("text")) == "hello", "decode(encode('hello')) is not 'hello'")
        var kw = Kw()
        kw.keys.append("tokens")
        kw.values.append(bytes_value(byte_tokens()))
        kw.keys.append("merges")
        kw.values.append(bytes_value(List[List[UInt8]]()))
        kw.put_text("pattern", "gpt2")
        kw.put_text("normalizer", "NFC")
        nfc = pb_new(String("Tokenizer"), kw)
        var fp = attr_text(nfc, String("fingerprint_"))
        require(fp == _fingerprint_reference(String("NFC")), "the NFC fingerprint does not carry normalizer:16.0.0")
        require(fp != attr_text(plain, String("fingerprint_")), "the NFC fingerprint equals the plain one")
    finally:
        pb_free(plain)
        if nfc != 0:
            pb_free(nfc)


def _vdf_items() -> List[List[UInt8]]:
    """test_vdf2_tokmodel_device `_tokens`: the 256 bytes, then th he the ' t' ' the' in ing ll 's."""
    var out = byte_tokens()
    var extra: List[String] = ["th", "he", "the", " t", " the", "in", "ing", "ll", "'s"]
    for i in range(len(extra)):  # small-loop(9 tokens)
        out.append(utf8_bytes(extra[i]))
    return out^


def _vdf_merges() -> List[List[UInt8]]:
    var parts: List[String] = ["t", "h", "h", "e", "th", "e", " ", "t", " t", "he", "i", "n", "in", "g", "l", "l", "'",
                               "s"]
    var out = List[List[UInt8]]()
    for i in range(len(parts)):  # small-loop(18 merge parts)
        out.append(utf8_bytes(parts[i]))
    return out^


def _vdf_tokenizer_kw(pattern: String, device: String) -> Kw:
    """`_make(pattern, device)`: added {"<|endoftext|>": 300, "<|end": 301, "aa": 302}."""
    var kw = Kw()
    kw.keys.append("tokens")
    kw.values.append(bytes_value(_vdf_items()))
    kw.keys.append("merges")
    kw.values.append(bytes_value(_vdf_merges()))
    kw.put_text("pattern", pattern)
    var keys: List[String] = ["<|endoftext|>", "<|end", "aa"]
    var nums: List[Float64] = [300.0, 301.0, 302.0]
    kw.keys.append("added")
    kw.values.append(dict_value(keys, nums, List[String]()))
    if device.byte_length() > 0:
        kw.put_text("device", device)
    return kw^


def _encode(tok: Int, text: String, allow: Bool) raises -> List[UInt8]:
    var kw = kw_text("text", text)
    kw.put_bool("split_special_tokens", not allow)
    var fields = call0(tok, String("encode"), kw)
    var at = field_at(fields, String("ids"))
    require(at >= 0, "encode answered no ids")
    return fields[at].data.copy()


def _decode_fields(tok: Int, method: String, ids: List[UInt8]) raises -> List[ResultArray]:
    var block = Block()
    block.raw(ids, MEMBER_I64, ints1(len(ids) // 8))
    return method_call(tok, method, MemberMatrix(), MemberMatrix(), Kw(), block, False)


def check_tokenizer_devices() raises:
    """test_vdf2_tokmodel_device: 938 (a bad word refused before any file is read), 941 ('gpu' on the CPU library),
    940 (the GPU gives the CPU's ids and bytes), 939 (the GPU refuses a bad id in the CPU's words), 937
    (from_pretrained on the GPU gives the CPU's ids)."""
    var bads: List[String] = ["tpu", "GPU"]
    var absent = scratch_dir(String("tokdev")) + "/absent"
    for i in range(2):  # small-loop(2 bad words)
        var kw = kw_text("path", absent)
        kw.put_text("device", bads[i])
        refused_with(pb_new_refusal(String("Tokenizer.from_pretrained"), kw), _BAD, "from_pretrained device " + bads[i])
    var k0 = kw_text("path", absent)
    k0.put_int("device", 0)
    refused_with(pb_new_refusal(String("Tokenizer.from_pretrained"), k0), _BAD, "from_pretrained device 0")
    if _column_host():
        var kg = kw_text("path", absent)
        kg.put_text("device", "gpu")
        refused_with(pb_new_refusal(String("Tokenizer.from_pretrained"), kg), _GPU_ABSENT,
                     "from_pretrained device 'gpu' on the CPU library")
        drop_dir(scratch_dir(String("tokdev")))
        return
    var texts: List[String] = ["the cat's hat<|endoftext|>the thing", "aaaaa <|end<|endoftext|>", "  in\n\n the  ",
                               "", "x"]
    var patterns: List[String] = ["gpt2", "llama3", "qwen2"]
    for p in range(3):  # small-loop(3 patterns)
        var cpu = pb_new(String("Tokenizer"), _vdf_tokenizer_kw(patterns[p], String("cpu")))
        var gpu = pb_new(String("Tokenizer"), _vdf_tokenizer_kw(patterns[p], String("gpu")))
        try:
            require(attr_text(gpu, String("device")) == "gpu", "the GPU tokenizer's device is not 'gpu'")
            for t in range(len(texts)):  # small-loop(5 texts)
                for allow in range(2):  # small-loop(allow_special False / True)
                    var ids = _encode(cpu, texts[t], allow == 1)
                    require(same_bytes(_encode(gpu, texts[t], allow == 1), ids),
                            patterns[p] + ": the GPU's ids differ for text " + String(t))
                    var cb = _decode_fields(cpu, String("decode_bytes"), ids)
                    var gb = _decode_fields(gpu, String("decode_bytes"), ids)
                    require(len(cb) > 0 and len(gb) > 0 and same_bytes(cb[0].data, gb[0].data),
                            patterns[p] + ": the GPU's decode_bytes differ for text " + String(t))
                    var cd = _decode_fields(cpu, String("decode"), ids)
                    var gd = _decode_fields(gpu, String("decode"), ids)
                    require(len(cd) > 0 and len(gd) > 0 and same_bytes(cd[0].data, gd[0].data),
                            patterns[p] + ": the GPU's decode differs for text " + String(t))
            if p == 0:
                # 939: decode_bytes([5, 299, 7]) gives the same bytes on both (299 has no token: skipped, as Hugging
                # Face's decode skips it); decode_bytes([5, -1, 7]) refused in the same words on both
                var gap = i64_bytes(_ids3(5, 299, 7))
                var gc = _decode_fields(cpu, String("decode_bytes"), gap)
                var gg = _decode_fields(gpu, String("decode_bytes"), gap)
                require(len(gc) > 0 and len(gg) > 0 and same_bytes(gc[0].data, gg[0].data),
                        "the GPU decodes an id with no token otherwise")
                var bad = i64_bytes(_ids3(5, -1, 7))
                var host = String("")
                var device = String("")
                try:
                    _ = _decode_fields(cpu, String("decode_bytes"), bad)
                except error:
                    host = String(error)
                try:
                    _ = _decode_fields(gpu, String("decode_bytes"), bad)
                except error:
                    device = String(error)
                require(host.byte_length() > 0 and device == host, "the GPU refuses a bad id in other words")
        finally:
            pb_free(cpu)
            pb_free(gpu)
    # 937: from_pretrained over a tokenizer.json of the same tables, CPU and GPU
    var directory = scratch_dir(String("tokdev"))
    try:
        # GPT-2 spells the space byte as U+0120 (byte 32 -> 256 + 32); the tokens keep the old test's ids 256 .. 264
        var sp = chr(0x120)
        var merges = (String("[\"t h\", \"h e\", \"th e\", \"") + sp + " t\", \"" + sp + "t he\", \"i n\", "
                      + "\"in g\", \"l l\", \"' s\"]")
        var vocab = (String(", \"th\": 256, \"he\": 257, \"the\": 258, \"") + sp + "t\": 259, \"" + sp
                     + "the\": 260, \"in\": 261, \"ing\": 262, \"ll\": 263, \"'s\": 264, \"<|endoftext|>\": 300")
        lm_write_tokenizer_json(directory, merges, vocab, String("[{\"content\": \"<|endoftext|>\", \"id\": 300}]"),
                                String("null"), String(LM_BYTE_LEVEL_CUT), String("null"))
        var kc = kw_text("path", directory)
        kc.put_text("device", "cpu")
        var kg = kw_text("path", directory)
        kg.put_text("device", "gpu")
        var cpu = pb_new(String("Tokenizer.from_pretrained"), kc)
        var gpu = pb_new(String("Tokenizer.from_pretrained"), kg)
        try:
            require(attr_text(gpu, String("device")) == "gpu", "from_pretrained's GPU device is not 'gpu'")
            for t in range(len(texts)):  # small-loop(5 texts)
                require(same_bytes(_encode(gpu, texts[t], True), _encode(cpu, texts[t], True)),
                        "from_pretrained: the GPU's ids differ for text " + String(t))
        finally:
            pb_free(cpu)
            pb_free(gpu)
    finally:
        drop_dir(directory)


def _ids_of(raw: List[UInt8]) -> List[Int]:
    """encode's I64 ids, little-endian words."""
    var out = List[Int](capacity=len(raw) // 8)
    for i in range(len(raw) // 8):  # small-loop(a few ids)
        var v = 0
        for b in range(8):  # small-loop(eight bytes)
            v |= Int(raw[8 * i + b]) << (8 * b)
        out.append(v)
    return out^


def _require_ids(got: List[Int], want: List[Int], what: String) raises:
    var same = len(got) == len(want)
    if same:
        for i in range(len(want)):  # small-loop(a few ids)
            if got[i] != want[i]:
                same = False
    if not same:
        var g = String("")
        for i in range(len(got)):  # small-loop(a few ids)
            g += String(got[i]) + " "
        raise Error(what + ": ids " + g + "differ from the ids worked by hand")


def check_tokenizer_json_forms() raises:
    """The tokenizer.json of the verify test identity.tokenizer-json.digits-added-holes
    (core/schema/verify_lanes.d/tokenizer_json.json, whose note works the ids out): the 256 bytes at id = byte,
    <|endoftext|> at 256 in the vocabulary and a special added token, 'he' 257 (merge 'h e'), NO id 258 (a hole),
    'the' 259 (merge 't he'), three spaces at 261 and two at 262 added beyond the vocabulary, special false; the
    pre_tokenizer Sequence[Digits(individual_digits true), ByteLevel]. Before 2026-12-16 the file was refused (the
    Digits step; the ids after the added token not dense from 0). Asserted: the ids by hand with and without
    allow_special, Digits keeping runs (individual_digits false) on the same text, decode rendering the added
    tokens, the hole refused at decode, and the GPU column's ids equal to these (the check runs on every column)."""
    var directory = scratch_dir(String("tokjson"))
    try:
        var added = String("[{\"id\": 256, \"content\": \"<|endoftext|>\", \"special\": true}, ")
        added += "{\"id\": 261, \"content\": \"   \", \"special\": false}, {\"id\": 262, \"content\": \"  \", \"special\": false}]"
        var vocab = String(", \"<|endoftext|>\": 256, \"he\": 257, \"the\": 259")
        var merges = String("[\"h e\", \"t he\"]")
        var individual = String("{\"type\": \"Sequence\", \"pretokenizers\": [{\"type\": \"Digits\", \"individual_digits\": ")
        individual += "true}, {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"use_regex\": true}]}"
        lm_write_tokenizer_json(directory, merges, vocab, added, String("null"), individual, String("null"))
        var tok = pb_new(String("Tokenizer.from_pretrained"), kw_text("path", directory))
        try:
            var text = String("the 12a   5 x  y") + chr(0x663) + "4"
            var want: List[Int] = [259, 32, 49, 50, 97, 261, 53, 32, 120, 262, 121, 217, 163, 52]
            # not special: the space runs are matched without allow_special, as Hugging Face matches them always
            _require_ids(_ids_of(_encode(tok, text, False)), want, "Digits + added tokens, allow_special False")
            _require_ids(_ids_of(_encode(tok, text, True)), want, "Digits + added tokens, allow_special True")
            var sp: List[Int] = [256, 257]
            _require_ids(_ids_of(_encode(tok, String("<|endoftext|>he"), True)), sp, "the special token")
            # " 5": a space before a digit is a piece of its own; "x1y22" each digit alone
            var spaced: List[Int] = [32, 53, 120, 49, 121, 50, 50]
            _require_ids(_ids_of(_encode(tok, String(" 5x1y22"), False)), spaced, "a space before a digit")
            # decode renders the added tokens' contents; the hole (id 258) and an id past the table (9999) render
            # nothing, as Hugging Face's decode skips them; a negative id is refused by position
            var back = _decode_fields(tok, String("decode_bytes"), i64_bytes(_ids3(256, 261, 257)))
            require(len(back) > 0 and same_bytes(back[0].data, utf8_bytes(String("<|endoftext|>   he"))),
                    "decode_bytes of 256 261 257 is not '<|endoftext|>   he'")
            var skipped = _decode_fields(tok, String("decode_bytes"), i64_bytes(_ids3(97, 258, 98)))
            require(len(skipped) > 0 and same_bytes(skipped[0].data, utf8_bytes(String("ab"))),
                    "decode_bytes of 97 258 98 is not 'ab' (the hole skipped)")
            var past = _decode_fields(tok, String("decode_bytes"), i64_bytes(_ids3(97, 9999, 98)))
            require(len(past) > 0 and same_bytes(past[0].data, utf8_bytes(String("ab"))),
                    "decode_bytes of 97 9999 98 is not 'ab' (the id past the table skipped)")
            var refused = String("")
            try:
                _ = _decode_fields(tok, String("decode_bytes"), i64_bytes(_ids3(97, -1, 98)))
            except error:
                refused = String(error)
            require(refused.find("at position 1") >= 0, "the negative id is not refused at position 1: " + refused)
        finally:
            pb_free(tok)
        # individual_digits false: a run of numbers is one piece ("12" stays one pre-token: no merge, two ids; the
        # run U+0663 '4' one pre-token)
        var runs = String("{\"type\": \"Sequence\", \"pretokenizers\": [{\"type\": \"Digits\", \"individual_digits\": ")
        runs += "false}, {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"use_regex\": true}]}"
        lm_write_tokenizer_json(directory, merges, vocab, added, String("null"), runs, String("null"))
        var tok2 = pb_new(String("Tokenizer.from_pretrained"), kw_text("path", directory))
        try:
            var text2 = String("the 12a ") + chr(0x663) + "4"
            # pieces 'the ', '12', 'a ', U+0663 '4': 'the' ' ' '1' '2' 'a' ' ' D9 A3 '4'
            var want2: List[Int] = [259, 32, 49, 50, 97, 32, 217, 163, 52]
            _require_ids(_ids_of(_encode(tok2, text2, False)), want2, "Digits keeping runs")
        finally:
            pb_free(tok2)
        # post_processor Sequence[ByteLevel, TemplateProcessing] (Llama 3's form): add_special_tokens puts the
        # template's <|endoftext|> (256) before the text; RobertaProcessing puts cls before and sep after
        var template = String("{\"type\": \"Sequence\", \"processors\": [{\"type\": \"ByteLevel\", \"trim_offsets\": false}, ")
        template += "{\"type\": \"TemplateProcessing\", \"single\": [{\"SpecialToken\": {\"id\": \"<|endoftext|>\", "
        template += "\"type_id\": 0}}, {\"Sequence\": {\"id\": \"A\", \"type_id\": 0}}], \"pair\": [], "
        template += "\"special_tokens\": {\"<|endoftext|>\": {\"id\": \"<|endoftext|>\", \"ids\": [256], "
        template += "\"tokens\": [\"<|endoftext|>\"]}}}]}"
        var roberta = String("{\"type\": \"RobertaProcessing\", \"sep\": [\"he\", 257], \"cls\": [\"<|endoftext|>\", 256], ")
        roberta += "\"trim_offsets\": true, \"add_prefix_space\": false}"
        for which in range(2):  # small-loop(the two post_processor forms)
            lm_write_tokenizer_json(directory, merges, vocab, added, String("null"), String(LM_BYTE_LEVEL_CUT),
                                    template if which == 0 else roberta)
            var tok3 = pb_new(String("Tokenizer.from_pretrained"), kw_text("path", directory))
            try:
                var kw = kw_text("text", "the")
                kw.put_bool("add_special_tokens", True)
                var fields = call0(tok3, String("encode"), kw)
                var at = field_at(fields, String("ids"))
                require(at >= 0, "encode answered no ids")
                var want3: List[Int] = [256, 259]
                if which == 1:
                    want3.append(257)
                _require_ids(_ids_of(fields[at].data), want3, "post_processor form " + String(which))
            finally:
                pb_free(tok3)
        # THE PAIR RULE (2026-12-16; FacebookAI/roberta-base's form): merges ["h e", "t h", "th e"] make he 258,
        # th 257, the 256 (ids NOT rising with the list) and 'ab' 270 is a token no merge makes. Hugging Face merges a
        # listed pair by list position: 'the' -> (h e) first -> [t, he], and (t, he) is no listed merge, so 116 258
        # (merging by id would give 'the' 256); 'th' -> 257; 'ab' -> 97 98 (no whole lookup without ignore_merges).
        # Added tokens: <m> (300, special, lstrip) and <r> (301, not special, rstrip). 'x  <m> y<r>  z' with the
        # default allow_special: <m> takes the two spaces before it, <r> the two after it: x | <m> | ' y' | <r> | z =
        # 120, 300, 32 121, 301, 122. With allow_special False <m> is text: 'x', ' ', ' <', 'm', '>', ' y' = 120, 32,
        # 32 60, 109, 62, 32 121, then <r> 301 and z 122.
        var pv = String(", \"the\": 256, \"th\": 257, \"he\": 258, \"ab\": 270")
        var pm = String("[\"h e\", \"t h\", \"th e\"]")
        var pa = String("[{\"id\": 300, \"content\": \"<m>\", \"special\": true, \"lstrip\": true}, ")
        pa += "{\"id\": 301, \"content\": \"<r>\", \"special\": false, \"rstrip\": true}]"
        lm_write_tokenizer_json(directory, pm, pv, pa, String("null"), String(LM_BYTE_LEVEL_CUT), String("null"))
        var kc4 = kw_text("path", directory)
        kc4.put_text("device", "cpu")
        var tok4 = pb_new(String("Tokenizer.from_pretrained"), kc4)
        try:
            var w1: List[Int] = [116, 258, 32, 97, 98]
            _require_ids(_ids_of(_encode(tok4, String("the ab"), True)), w1, "the pair rule")
            var w2: List[Int] = [257]
            _require_ids(_ids_of(_encode(tok4, String("th"), True)), w2, "the pair rule, a listed pair")
            var w3: List[Int] = [120, 300, 32, 121, 301, 122]
            _require_ids(_ids_of(_encode(tok4, String("x  <m> y<r>  z"), True)), w3, "lstrip / rstrip")
            var w4: List[Int] = [120, 32, 32, 60, 109, 62, 32, 121, 301, 122]
            _require_ids(_ids_of(_encode(tok4, String("x  <m> y<r>  z"), False)), w4, "lstrip / rstrip, literal")
            # the default (no split_special_tokens given) matches the special token, as Hugging Face's encode does
            var fields = call0(tok4, String("encode"), kw_text("text", "x  <m> y<r>  z"))
            var at = field_at(fields, String("ids"))
            require(at >= 0, "encode answered no ids")
            _require_ids(_ids_of(fields[at].data), w3, "allow_special's default")
        finally:
            pb_free(tok4)
        # A BYTE WITH NO TOKEN (2026-12-16, lane w411; GPT-NeoX, SmolLM and StarCoder leave single bytes out): the
        # added token '<x-id>' owns id 120, so the byte 'x' (0x78) has no token; 'ab' 300 (merge 'a b'). No unk_token:
        # Hugging Face drops the byte and the bytes either side join: 'axb' -> a, b -> 'ab' = 300; 'a x' -> 'a', ' '
        # = 97, 32; 'x' -> nothing.
        var xa = String("[{\"id\": 120, \"content\": \"<x-id>\", \"special\": true}, ")
        xa += "{\"id\": 301, \"content\": \"<unk>\", \"special\": true}]"
        lm_write_tokenizer_json(directory, String("[\"a b\"]"), String(", \"ab\": 300"), xa, String("null"),
                                String(LM_BYTE_LEVEL_CUT), String("null"))
        var tok5 = pb_new(String("Tokenizer.from_pretrained"), kw_text("path", directory))
        try:
            var d1: List[Int] = [300]
            _require_ids(_ids_of(_encode(tok5, String("axb"), True)), d1, "a dropped byte")
            var d2: List[Int] = [97, 32]
            _require_ids(_ids_of(_encode(tok5, String("a x"), True)), d2, "a dropped byte, a piece of it")
            var d3 = List[Int]()
            _require_ids(_ids_of(_encode(tok5, String("x"), True)), d3, "a dropped byte alone")
        finally:
            pb_free(tok5)
        # the same with model.unk_token '<unk>' (301): each such byte is 301 and the bytes either side do not join
        # ('axxb' -> 97, 301, 301, 98); with fuse_unk a run of them is one 301 (97, 301, 98). The model's keys are
        # written after its merges list (the fixture writer puts the merges JSON there).
        for fuse in range(2):  # small-loop(fuse_unk false / true)
            var mj = String("[\"a b\"], \"unk_token\": \"<unk>\", \"fuse_unk\": ") + (String("true") if fuse == 1
                                                                                        else String("false"))
            lm_write_tokenizer_json(directory, mj, String(", \"ab\": 300"), xa, String("null"),
                                    String(LM_BYTE_LEVEL_CUT), String("null"))
            var tok6 = pb_new(String("Tokenizer.from_pretrained"), kw_text("path", directory))
            try:
                var u: List[Int] = [97, 301]
                if fuse == 0:
                    u.append(301)
                u.append(98)
                _require_ids(_ids_of(_encode(tok6, String("axxb"), True)), u, "the unk id, fuse_unk " + String(fuse))
            finally:
                pb_free(tok6)
        # TWO MERGES MAKE ONE TOKEN (Llama 3.2's 'ĠĠ ĠĠ' and 'Ġ ĠĠĠ'): merges ['b c', 'a b', 'ab c', 'a bc'] make
        # bc 300, ab 301 and abc 302 twice. Each pair merges at its own place: 'abc' -> (b c) first (position 0) ->
        # [a, bc] -> (a bc) (position 3) -> 302; 'abd' -> (a b) -> 301, 100.
        lm_write_tokenizer_json(directory, String("[\"b c\", \"a b\", \"ab c\", \"a bc\"]"),
                                String(", \"bc\": 300, \"ab\": 301, \"abc\": 302"), String("[]"), String("null"),
                                String(LM_BYTE_LEVEL_CUT), String("null"))
        var tok7 = pb_new(String("Tokenizer.from_pretrained"), kw_text("path", directory))
        try:
            var m1: List[Int] = [302]
            _require_ids(_ids_of(_encode(tok7, String("abc"), True)), m1, "a token two merges make")
            var m2: List[Int] = [301, 100]
            _require_ids(_ids_of(_encode(tok7, String("abd"), True)), m2, "a token two merges make, another word")
        finally:
            pb_free(tok7)
    finally:
        drop_dir(directory)


def _ids3(a: Int, b: Int, c: Int) -> List[Int]:
    var out: List[Int] = [a, b, c]
    return out^


def _bpe(device: String) raises -> Int:
    """BpeTokenizer.from_token_bytes([bytes([i]) for i in range(256)], device=device)."""
    var kw = Kw()
    kw.keys.append("tokens")
    kw.values.append(bytes_value(byte_tokens()))
    kw.put_text("device", device)
    return pb_new(String("BpeTokenizer.from_token_bytes"), kw)


def _bpe_ids(tok: Int, method: String, ids: List[Int], lengths: List[Int]) raises -> List[ResultArray]:
    """decode(ids) / decode_batch(ids back to back, lengths): X int64 ids, Y the per-sequence counts."""
    var xb = i64_bytes(ids)
    var yb = i64_bytes(lengths)
    var y = view_of(yb, MEMBER_I64, len(lengths), 1) if len(lengths) > 0 else MemberMatrix()
    var block = Block()
    var out = method_call(tok, method, view_of(xb, MEMBER_I64, 1, len(ids)), y, Kw(), block, False)
    _ = len(xb)
    _ = len(yb)
    return out^


def _bpe_ids_refusal(tok: Int, method: String, ids: List[Int], lengths: List[Int]) raises -> String:
    try:
        _ = _bpe_ids(tok, method, ids, lengths)
    except error:
        return String(error)
    return String("")


def _bpe_text(tok: Int, method: String, docs: List[String], allow: Bool) raises -> List[ResultArray]:
    """encode(text) / encode_batch(documents): X the UTF-8 bytes back to back, Y the byte counts (batch)."""
    var data = List[UInt8]()
    var lengths = List[Int]()
    for i in range(len(docs)):  # small-loop(a few documents)
        var b = utf8_bytes(docs[i])
        for k in range(len(b)):  # small-loop(a document's bytes)
            data.append(b[k])
        lengths.append(len(b))
    if len(data) == 0:
        data.append(UInt8(0))
    var yb = i64_bytes(lengths)
    var x = view_of(data, MEMBER_U8, 1, len(data))
    var y = view_of(yb, MEMBER_I64, len(lengths), 1) if method == "encode_batch" else MemberMatrix()
    var block = Block()
    var kw = Kw()
    if allow:
        kw.put_text("allowed_special", "all")
    var out = method_call(tok, method, x, y, kw, block, False)
    _ = len(data)
    _ = len(yb)
    return out^


def check_bpe_devices() raises:
    """test_vdf_parallel_device: 966 (the earliest sequence's error first), 971 (the GPU round trip), 973 (the
    trainer's device)."""
    var devices = List[String]()
    devices.append(String("cpu"))
    if not _column_host():
        devices.append(String("gpu"))
    for d in range(len(devices)):  # small-loop(this library's devices)
        var tok = _bpe(devices[d])
        try:
            refused_with(_bpe_ids_refusal(tok, String("decode_batch"), ints2(999, 1), ints2(1, 1)),
                         "id 999 at position 0 is outside", devices[d] + " decode_batch([[999], [1]])")
        finally:
            pb_free(tok)
    if _column_host():
        var tk = kw_int("vocab_size", 300)
        tk.put_text("device", "gpu")
        refused_with(pb_new_refusal(String("BpeVocabularyTrainer"), tk), _GPU_ABSENT,
                     "BpeVocabularyTrainer(device='gpu') on the CPU library")
        return
    # 971: the GPU round trip
    var gpu = _bpe(String("gpu"))
    try:
        var one: List[String] = ["ab cd"]
        var enc = _bpe_text(gpu, String("encode"), one, False)
        var at = field_at(enc, String("ids"))
        require(at >= 0, "encode answered no ids")
        var ids = i32_words(enc[at].data)
        var dec = _bpe_ids(gpu, String("decode"), ids, List[Int]())
        require(text_field(dec, String("text")) == "ab cd", "the GPU's decode(encode('ab cd')) is not 'ab cd'")
        var docs: List[String] = ["a", "", "b<|endoftext|>"]
        var eb = _bpe_text(gpu, String("encode_batch"), docs, True)
        var all_ids = i32_words(eb[field_at(eb, String("ids"))].data)
        var counts_f = eb[field_at(eb, String("counts"))].data.copy()
        var counts = List[Int]()
        var cp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(counts_f.unsafe_ptr()))
        for i in range(len(counts_f) // 8):  # small-loop(3 counts)
            counts.append(Int(cp[i]))
        _ = len(counts_f)
        var db = _bpe_ids(gpu, String("decode_batch"), all_ids, counts)
        require(text_field(db, String("text")) == "ab<|endoftext|>", "decode_batch(encode_batch(...)) is not the texts")
        refused_with(_bpe_ids_refusal(gpu, String("decode"), ints2(1, 999), List[Int]()),
                     "id 999 at position 1 is outside", "the GPU's decode([1, 999])")
    finally:
        pb_free(gpu)
    # 973: the GPU trainer trains, for a small and a large vocabulary
    var sizes: List[Int] = [260, 50000]
    for i in range(2):  # small-loop(2 sizes)
        var tk = kw_int("vocab_size", sizes[i])
        tk.put_text("device", "gpu")
        var trainer = pb_new(String("BpeVocabularyTrainer"), tk)
        try:
            var docs: List[String] = ["abab abab", "ab"]
            var data = List[UInt8]()
            var lengths = List[Int]()
            for k in range(2):  # small-loop(2 documents)
                var b = utf8_bytes(docs[k])
                for j in range(len(b)):  # small-loop(a document's bytes)
                    data.append(b[j])
                lengths.append(len(b))
            var yb = i64_bytes(lengths)
            var block = Block()
            var made = method_call(trainer, String("train"), view_of(data, MEMBER_U8, 1, len(data)),
                                   view_of(yb, MEMBER_I64, 2, 1), Kw(), block, True)
            _ = len(data)
            _ = len(yb)
            pb_free(state_of(made))
        finally:
            pb_free(trainer)


def _run(mut failures: Failures, name: String, which: Int):
    failures.ran += 1
    try:
        if which == 0:
            check_counts()
        elif which == 1:
            check_eos()
        elif which == 2:
            check_failed_read()
        elif which == 3:
            check_positions()
        elif which == 4:
            check_checkpoint_policy()
        elif which == 5:
            check_fingerprint()
        elif which == 6:
            check_tokenizer_devices()
        elif which == 7:
            check_bpe_devices()
        else:
            check_tokenizer_json_forms()
    except error:
        failures.note(name, error)


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = ["counts", "eos", "failed_read", "positions", "checkpoint_policy", "fingerprint",
                               "tokenizer_devices", "bpe_devices", "tokenizer_json_forms"]
    for k in range(len(names)):  # small-loop(9 checks)
        _run(failures, names[k], k)
    failures.raise_if_any(String("parity_c lm"))
