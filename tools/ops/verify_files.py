# SPDX-License-Identifier: Apache-2.0
"""WHAT A VERIFY TEST MAY STATE OF A FILE IT WROTE AND OF A DIGEST (lane w1035), read in one place for
tools/ops/gen_member_schema.py (an estimator test's "expect" and a call's), gen_verify_table.py (a function test's) and
verify_method_coverage.py. Three expectations:

  {"name": "{verify_dir}/<file>", "text": T} or {.., "contains": T}
        the text of a scratch file a call of the test wrote (core/verify_run.mojo `_file_check`): judged with the call the
        list is of, so the call that wrote it has run
  {"name": an output, "sha256_of_file": "{verify_dir}/<file>"}
        the output is the SHA-256 of that file, as 64 lower-case hex digits: a checkpoint holds a model's bytes, which no
        hand states, and its digest is right exactly when it is the file's
  {"name": an output, "sha256_of": [parts], "json": true}
        the output is the SHA-256 of the bytes the parts state: a digest of this library's own framing, whose bytes the
        test writes out. It is computed here with Python's hashlib, never by the library, and stated as a text ("json": the
        answer is that text in quotes). A part is {"text": its UTF-8 bytes}, {"u64": an integer, 8 bytes little-endian},
        {"f32": [numbers], 4 bytes each little-endian}, {"hex": bytes} or {"sha256": [parts]}, the 32 bytes of their digest."""
import hashlib
import re
import struct

SCRATCH = "{verify_dir}/"
_FILE = re.compile(r"^\{verify_dir\}(/(?!\.\.?(/|$))[A-Za-z0-9_.-]+)+$")


def file_named(name):
    """Whether an expectation's name is a scratch file's."""
    return isinstance(name, str) and name.startswith(SCRATCH)


def framed(parts):
    """The bytes a list of parts states (module note), or None when one is malformed or the list is empty."""
    if not isinstance(parts, list) or not parts:
        return None
    out = b""
    for part in parts:
        if not isinstance(part, dict) or len(part) != 1:
            return None
        (form, value), = part.items()
        if form == "text" and isinstance(value, str):
            out += value.encode("utf-8")
        elif form == "u64" and isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 2 ** 64:
            out += struct.pack("<Q", value)
        elif form == "f32" and isinstance(value, list) and value and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            out += struct.pack("<%df" % len(value), *value)
        elif form == "hex" and isinstance(value, str) and re.match(r"^([0-9a-f]{2})+$", value):
            out += bytes.fromhex(value)
        elif form == "sha256":
            inner = framed(value)
            if inner is None:
                return None
            out += hashlib.sha256(inner).digest()
        else:
            return None
    return out


def is_file_or_digest(x):
    """Whether expectation `x` is of one of the three forms, well made or not."""
    return isinstance(x, dict) and (file_named(x.get("name")) or "sha256_of_file" in x or "sha256_of" in x)


def read_file_or_digest(x):
    """Such an expectation as the table takes it: {"name", "text" | "contains"} or {"name", "sha256_of_file"}; None when it
    is malformed."""
    keys, name = set(x) - {"note"}, x.get("name")
    if not isinstance(name, str) or not name or name.startswith("@"):
        return None
    if file_named(name):
        word = next(iter(keys - {"name"}), "")
        if not _FILE.match(name) or keys != {"name", word} or word not in ("text", "contains") \
                or not isinstance(x[word], str) or (word == "contains" and not x[word]):
            return None
        return {"name": name, word: x[word]}
    if "sha256_of_file" in x:
        path = x["sha256_of_file"]
        if keys != {"name", "sha256_of_file"} or not isinstance(path, str) or not _FILE.match(path):
            return None
        return {"name": name, "sha256_of_file": path}
    stated = framed(x["sha256_of"])
    if keys - {"json"} != {"name", "sha256_of"} or x.get("json", True) is not True or stated is None:
        return None
    digits = hashlib.sha256(stated).hexdigest()
    return {"name": name, "text": '"%s"' % digits if "json" in x else digits}
