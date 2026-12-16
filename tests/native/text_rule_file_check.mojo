# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Native check of the text rule for what a file reader builds (core/text_utf8.mojo, "validate once at admission"):

  - `text_of_file`, the one check of a file kept whole as text or parsed whole (config.json, a rank file): valid
    UTF-8 comes back byte for byte; a byte that begins no UTF-8 sequence, a sequence cut short by the end of the
    file, an overlong form and a surrogate are each refused in words naming the file, what it is and the first byte
    that is not text;
  - `text_of_file_replaced`, for a reader that keeps only some of a file's texts (a tree model file, a control
    stream): never refused; the first byte that is not text is reported and replaced by U+FFFD, which
    `text_holds_replacement` finds in a kept text;
  - core/native_json_value.mojo `json_parse` (a safetensors header, a tokenizer's JSON, a weights index): a string or
    a member name holding bytes that are not UTF-8 is refused at its place in the document; valid UTF-8 written as it
    stands, and an escape, are kept.

Light fixture: a few bytes each. Nothing to split.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from core.text_utf8 import text_of_file, text_of_file_replaced, text_holds_replacement
from core.native_json_value import JsonDoc, json_parse, json_member, json_string


def _raw(text: String, first: Int, second: Int) -> List[UInt8]:
    """`text`'s bytes with each '#' replaced by the byte `first` and each '%' by the byte `second`."""
    var view = text.as_bytes()
    var raw = List[UInt8](capacity=len(view))
    for i in range(len(view)):
        if view[i] == UInt8(35):
            raw.append(UInt8(first))
        elif view[i] == UInt8(37):
            raw.append(UInt8(second))
        else:
            raw.append(view[i])
    return raw^


def _file_refusal(raw: List[UInt8]) -> String:
    """The words `text_of_file` refuses `raw` in, "" when it is served."""
    try:
        _ = text_of_file(raw, String("a/model.json"), String("the model file"))
    except error:
        return String(error)
    return String("")


def _json_refusal(raw: List[UInt8]) -> String:
    """The words `json_parse` refuses `raw` in, "" when it is served."""
    var doc = JsonDoc()
    try:
        _ = json_parse(doc, raw)
    except error:
        return String(error)
    return String("")


def test_a_file_of_valid_text_is_kept_byte_for_byte() raises:
    var raw = _raw(String("a=#%\n"), 0xC3, 0xA9)  # the two bytes of U+00E9
    var text = text_of_file(raw, String("a/model.json"), String("the model file"))
    var kept = text.as_bytes()
    require(len(kept) == 5, "five bytes kept, got " + String(len(kept)))
    require(kept[2] == UInt8(0xC3) and kept[3] == UInt8(0xA9), "the two bytes of U+00E9 are kept as they stand")
    var empty = List[UInt8]()
    require(text_of_file(empty, String("a/empty"), String("the model file")).byte_length() == 0,
            "an empty file is the empty text")
    _ = len(kept)


def test_a_file_that_is_not_text_is_refused_naming_the_file_and_the_byte() raises:
    var words = _file_refusal(_raw(String("a#b"), 0xFF, 0))
    require(words == "ValueError: a/model.json: the model file is not valid UTF-8 text (its byte 1)",
            "a byte that begins no sequence: " + words)
    words = _file_refusal(_raw(String("ab#"), 0xC3, 0))
    require(words == "ValueError: a/model.json: the model file is not valid UTF-8 text (its byte 2)",
            "a sequence cut short by the end of the file: " + words)
    words = _file_refusal(_raw(String("#%"), 0xC0, 0x80))
    require(words == "ValueError: a/model.json: the model file is not valid UTF-8 text (its byte 0)",
            "an overlong form: " + words)
    words = _file_refusal(_raw(String("#%%"), 0xED, 0xA0))
    require(words == "ValueError: a/model.json: the model file is not valid UTF-8 text (its byte 0)",
            "a surrogate: " + words)


def test_a_file_whose_reader_keeps_only_some_texts_is_never_refused_for_a_discarded_byte() raises:
    # a valid file: kept byte for byte, no byte reported
    var first_bad = 7
    var text = text_of_file_replaced(_raw(String("a=#%\n"), 0xC3, 0xA9), first_bad)
    require(first_bad == -1, "a valid file reports no byte, got " + String(first_bad))
    require(text.byte_length() == 5, "five bytes kept, got " + String(text.byte_length()))
    require(not text_holds_replacement(text), "a valid text holds no replaced byte")
    # the byte ff at offset 2: reported, and replaced by the three bytes of U+FFFD (5 bytes become 7)
    text = text_of_file_replaced(_raw(String("a=#b\n"), 0xFF, 0), first_bad)
    require(first_bad == 2, "the first byte that is not text is byte 2, got " + String(first_bad))
    require(text.byte_length() == 7, "the byte is replaced by U+FFFD's three bytes, got " + String(text.byte_length()))
    require(text_holds_replacement(text), "the text holds the replaced byte")
    var kept = text.as_bytes()
    require(kept[2] == UInt8(0xEF) and kept[3] == UInt8(0xBF) and kept[4] == UInt8(0xBD) and kept[5] == UInt8(98),
            "U+FFFD stands where the byte was, the rest as it was")
    _ = text.byte_length()  # `kept` is a view of it
    # a text of fewer than three bytes, and one that ends with U+FFFD
    require(not text_holds_replacement(String("ab")), "two bytes hold no U+FFFD")
    text = text_of_file_replaced(_raw(String("#"), 0xFF, 0), first_bad)
    require(first_bad == 0 and text_holds_replacement(text), "a file of the one byte ff is U+FFFD")


def test_a_json_string_that_is_not_text_is_refused_at_its_place() raises:
    # {"k":"<ff>"}: the string's closing quote is byte 7, the reader then stands at byte 8
    var words = _json_refusal(_raw(String("{\"k\":\"#\"}"), 0xFF, 0))
    require(words == "JSON: a string that is not valid UTF-8 text ends at 8", "a string value: " + words)
    # {"<ff>":1}: the member name's closing quote is byte 3
    words = _json_refusal(_raw(String("{\"#\":1}"), 0xFF, 0))
    require(words == "JSON: a string that is not valid UTF-8 text ends at 4", "a member name: " + words)
    # a sequence cut short by the closing quote
    words = _json_refusal(_raw(String("{\"k\":\"a#\"}"), 0xC3, 0))
    require(words == "JSON: a string that is not valid UTF-8 text ends at 9", "a sequence cut short: " + words)


def test_json_text_that_is_valid_is_kept() raises:
    var doc = JsonDoc()
    var root = json_parse(doc, _raw(String("{\"k\":\"#%\",\"e\":\"\\u00e9\",\"a\":\"plain\"}"), 0xC3, 0xA9))
    var written = json_string(doc, json_member(doc, root, String("k")))
    var escaped = json_string(doc, json_member(doc, root, String("e")))
    require(written.byte_length() == 2, "U+00E9 written as its two bytes is kept, got "
            + String(written.byte_length()) + " bytes")
    require(written == escaped, "the bytes as they stand and the escape are the same text")
    require(json_string(doc, json_member(doc, root, String("a"))) == "plain", "an ASCII string is kept")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
