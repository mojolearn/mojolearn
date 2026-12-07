# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TOKENIZER'S TEXT WORK IN CORE (lane LM1, pass 3, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 2.5): what the
Python doors of `BpeTokenizer` / `TrainedBpeVocabulary` (bindings/tokenizer_public_native_door.mojo) asked CPython to
do, written once in Mojo so the C library answers the same bytes without Python:

  utf8_decode_into(src, n, policy, mut dst)   `bytes.decode("utf-8", errors)` of the decoded ids (the door's
                                              `TokenizerUtf8Policy.decode`, CPython's PyUnicode_DecodeUTF8): the
                                              result as UTF-8 bytes, invalid input handled by the error policy
  utf8_policy_code(name)                      the policy code of an `errors` name, -1 for a name that is not one of
                                              CPython's builtin UTF-8 policies (the door's admission list,
                                              `_connect_error_handlers`)
  py_str_repr(text)                           Python's repr of a str (the door's `_py_repr` in refusal and repr texts)
  bpe_identity_json(sha, ranks)               `BpeTokenizer.identity` as JSON text (the door's `_identity` dict, in its
                                              key order: schema, sha256, n_ranks, n_vocab, endoftext_id)

THE UTF-8 RULE is CPython's (Objects/stringlib/codecs.h `utf8_decode` + Objects/unicodeobject.c
`unicode_decode_utf8`): a lead byte C2..DF takes one continuation, E0 (A0..BF), E1..EC / EE..EF (80..BF), ED
(80..9F) two, F0 (90..BF), F1..F3 (80..BF), F4 (80..8F) three; every other continuation 80..BF. An invalid sequence is
its MAXIMAL SUBPART (the lead byte and the valid continuations after it): "invalid start byte" (one byte), "invalid
continuation byte" (the bytes before the first bad continuation), "unexpected end of data" (the rest of the input). The
policies: strict raises UnicodeDecodeError in CPython's words; replace writes one U+FFFD per subpart; ignore drops it;
backslashreplace writes \\xNN per byte. surrogateescape and surrogatepass return lone surrogates for such input, which
UTF-8 text (every C string, every adapter's text) cannot hold: the C path refuses that input in words naming the
alternative (decode_bytes returns the bytes themselves); valid input decodes exactly as with every other policy.

Typed Mojo only, no module state. Cost: one pass over the decoded bytes per call (the door's CPython decode is the same
pass), the output appended into the caller's list (its capacity kept across calls by the member). Serial by nature:
a UTF-8 decode is a left-to-right scan whose positions depend on the bytes before them.
"""
from core.native_json_value import (
    JsonDoc, json_add_int, json_add_object, json_add_string, json_put, json_write,
)

comptime UTF8_STRICT = 0
comptime UTF8_REPLACE = 1
comptime UTF8_IGNORE = 2
comptime UTF8_BACKSLASHREPLACE = 3
comptime UTF8_SURROGATEESCAPE = 4
comptime UTF8_SURROGATEPASS = 5

#: the door's words for an `errors` that is not a builtin policy (bindings/tokenizer_public_native_door.mojo:543)
comptime UTF8_POLICY_TEXT = "ValueError: tokenizer decode requires a builtin UTF-8 error policy"
comptime VOCABULARY_IDENTITY_SCHEMA = "mojolearn.bpe-vocabulary.v1"
comptime _HEX = "0123456789abcdef"


def utf8_policy_code(name: String) -> Int:
    """The policy code of `errors` (UTF8_*), -1 when it is not one of CPython's builtin UTF-8 policies (the door
    admits exactly these six: `_connect_error_handlers`, bindings/tokenizer_public_native_door.mojo:341)."""
    if name == "strict":
        return UTF8_STRICT
    if name == "replace":
        return UTF8_REPLACE
    if name == "ignore":
        return UTF8_IGNORE
    if name == "backslashreplace":
        return UTF8_BACKSLASHREPLACE
    if name == "surrogateescape":
        return UTF8_SURROGATEESCAPE
    if name == "surrogatepass":
        return UTF8_SURROGATEPASS
    return -1


def _hex2(mut text: String, b: Int):
    var d = String(_HEX).as_bytes()
    var one = List[UInt8](capacity=2)
    one.append(d[(b >> 4) & 15])
    one.append(d[b & 15])
    text += String(StringSlice(unsafe_from_utf8=Span(one)))


def _bad_text(src: MutPointer[UInt8, MutUntrackedOrigin], start: Int, end: Int, reason: String) -> String:
    """CPython's UnicodeDecodeError words (Objects/exceptions.c `UnicodeDecodeError_str`): one byte by its value,
    several by their position range."""
    var text = String("UnicodeDecodeError: 'utf-8' codec can't decode ")
    if end - start == 1:
        text += "byte 0x"
        _hex2(text, Int(src[start]))
        text += " in position " + String(start) + ": " + reason
    else:
        text += "bytes in position " + String(start) + "-" + String(end - 1) + ": " + reason
    return text^


def _bad(src: MutPointer[UInt8, MutUntrackedOrigin], start: Int, end: Int, reason: String, policy: Int,
         mut dst: List[UInt8]) raises:
    """One invalid subpart [start, end) by the policy (module note)."""
    if policy == UTF8_REPLACE:
        dst.append(UInt8(0xEF))
        dst.append(UInt8(0xBF))
        dst.append(UInt8(0xBD))
    elif policy == UTF8_IGNORE:
        pass
    elif policy == UTF8_BACKSLASHREPLACE:
        var d = String(_HEX).as_bytes()
        for k in range(start, end):  # small-loop(the bytes of one invalid subpart: at most four)
            var b = Int(src[k])
            dst.append(UInt8(92))
            dst.append(UInt8(120))
            dst.append(d[(b >> 4) & 15])
            dst.append(d[b & 15])
    elif policy == UTF8_SURROGATEESCAPE:
        raise Error(_surrogate_text("surrogateescape", _bad_text(src, start, end, reason)))
    else:
        # strict, and surrogatepass on anything but an encoded surrogate (CPython's surrogatepass handler re-raises
        # every other error)
        raise Error(_bad_text(src, start, end, reason))


def _surrogate_text(policy: String, error: String) -> String:
    return ("ValueError: mojolearn core C API: decode(errors='" + policy + "') returns lone surrogates for these "
        + "bytes (" + error + "), which UTF-8 text cannot hold; decode_bytes returns the bytes themselves")


def utf8_decode_into(address: Int, n: Int, policy: Int, mut dst: List[UInt8]) raises:
    """`bytes(n at address).decode("utf-8", errors)` appended to `dst` as UTF-8 bytes (module note). Valid input is
    copied as it is; an invalid subpart is handled by `policy` (UTF8_*)."""
    if n <= 0:
        return
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address)
    var i = 0
    while i < n:  # serial by nature: a UTF-8 scan (module note)
        var b = Int(src[i])
        if b < 0x80:
            dst.append(UInt8(b))
            i += 1
            continue
        var need = 0
        var lo = 0x80
        var hi = 0xBF
        if b >= 0xC2 and b <= 0xDF:
            need = 1
        elif b == 0xE0:
            need = 2
            lo = 0xA0
        elif (b >= 0xE1 and b <= 0xEC) or b == 0xEE or b == 0xEF:
            need = 2
        elif b == 0xED:
            need = 2
            hi = 0x9F
            if policy == UTF8_SURROGATEPASS and i + 1 < n and Int(src[i + 1]) >= 0xA0 and Int(src[i + 1]) <= 0xBF:
                # an encoded surrogate, which surrogatepass decodes to a lone surrogate (module note)
                raise Error(_surrogate_text("surrogatepass", _bad_text(src, i, i + 1, "invalid continuation byte")))
        elif b == 0xF0:
            need = 3
            lo = 0x90
        elif b >= 0xF1 and b <= 0xF3:
            need = 3
        elif b == 0xF4:
            need = 3
            hi = 0x8F
        else:
            _bad(src, i, i + 1, "invalid start byte", policy, dst)
            i += 1
            continue
        var good = 1
        var cut = False
        for j in range(1, need + 1):  # small-loop(the continuation bytes of one sequence: at most three)
            if i + j >= n:
                cut = True
                break
            var c = Int(src[i + j])
            var low = lo if j == 1 else 0x80
            var high = hi if j == 1 else 0xBF
            if c < low or c > high:
                break
            good = j + 1
        if good == need + 1:
            for j in range(need + 1):  # small-loop(the bytes of one valid sequence)
                dst.append(src[i + j])
            i += need + 1
        elif cut:
            _bad(src, i, n, "unexpected end of data", policy, dst)
            i = n
        else:
            _bad(src, i, i + good, "invalid continuation byte", policy, dst)
            i += good


def py_str_repr(text: String) -> String:
    """Python's repr of a str (Objects/unicodeobject.c `unicode_repr`): single quotes unless the text holds a single
    quote and no double quote; backslash, the quote, \\t \\n \\r escaped; other C0 controls, DEL and the C1 controls
    U+0080..U+00A0 as \\xNN; every other character as it is. (CPython also escapes the non-printable characters above
    U+00A0 as \\uXXXX: none occurs in a path or a token spelling this file prints; open doubt in the lane RESULT.)"""
    var view = text.as_bytes()
    var has_single = False
    var has_double = False
    for i in range(len(view)):  # small-loop(the bytes of one str, once per refusal or repr)
        if Int(view[i]) == 39:
            has_single = True
        elif Int(view[i]) == 34:
            has_double = True
    var quote = 34 if has_single and not has_double else 39
    var out = List[UInt8](capacity=len(view) + 2)
    out.append(UInt8(quote))
    var i = 0
    var d = String(_HEX).as_bytes()
    while i < len(view):  # small-loop(the bytes of one str)
        var c = Int(view[i])
        if c == quote or c == 92:
            out.append(UInt8(92))
            out.append(UInt8(c))
        elif c == 9 or c == 10 or c == 13:
            out.append(UInt8(92))
            out.append(UInt8(116) if c == 9 else (UInt8(110) if c == 10 else UInt8(114)))
        elif c < 32 or c == 127:
            out.append(UInt8(92))
            out.append(UInt8(120))
            out.append(d[(c >> 4) & 15])
            out.append(d[c & 15])
        elif c == 0xC2 and i + 1 < len(view) and Int(view[i + 1]) >= 0x80 and Int(view[i + 1]) <= 0xA0:
            var cp = Int(view[i + 1])
            out.append(UInt8(92))
            out.append(UInt8(120))
            out.append(d[(cp >> 4) & 15])
            out.append(d[cp & 15])
            i += 1
        else:
            out.append(UInt8(c))
        i += 1
    out.append(UInt8(quote))
    var result = String(StringSlice(unsafe_from_utf8=Span(out)))
    _ = len(out)
    return result^


def bpe_identity_json(sha: String, ranks: Int) raises -> List[UInt8]:
    """`identity` (the door's `_identity`, bindings/tokenizer_public_native_door.mojo:597-604) as JSON text: the dict
    {schema, sha256, n_ranks, n_vocab, endoftext_id} in that key order."""
    var doc = JsonDoc()
    var node = json_add_object(doc)
    json_put(doc, node, "schema", json_add_string(doc, VOCABULARY_IDENTITY_SCHEMA))
    json_put(doc, node, "sha256", json_add_string(doc, sha))
    json_put(doc, node, "n_ranks", json_add_int(doc, ranks))
    json_put(doc, node, "n_vocab", json_add_int(doc, ranks + 1))
    json_put(doc, node, "endoftext_id", json_add_int(doc, ranks))
    var out = List[UInt8]()
    json_write(doc, node, out)
    return out^
