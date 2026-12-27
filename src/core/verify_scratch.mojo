# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE VERIFY'S SCRATCH DIRECTORY (lane integ2, 2026-12-07: misc-a2 W-VERIFY-SAVE, lm1b W-V2): one directory per
verify process under the temporary directory ($TMPDIR, else /tmp): `mojolearn-verify-<pid>`, made at its first use. A
lane that needs a file (a make saved by the core's own save body, whose path is the function's value; a text value
that starts "{verify_dir}") writes it there; the lane removes the files it wrote after its call. Two verify processes
never share one (the process id); a later run of the same process reuses it.

THE PACKAGED MODELS (lane w526, 2026-12-21): a lane's text value that starts "{models_dir}/" stands for the bytes of a
model file the package ships in its models directory (MNIST-12, MobileNet V3 Small, BERT-Tiny), found at run time by
core/package_models.mojo `package_model_path` and read once, by the lane's digest check (core/verify_run.mojo
`_package_check`, `_package_value`): never written here, never removed, and never embedded in a compiled library.

Serial by nature: a few small files per lane run, never in a loop of the product."""
from std.os import getenv, mkdir, remove
from std.os.path import isdir
from std.ffi import c_int, external_call

#: the prefix of a lane's text value that names a file of the scratch directory (lm1b W-V2)
comptime VERIFY_DIR_MARK = "{verify_dir}"
#: the prefix of a lane's text value that stands for the BYTES of a packaged model file: "{models_dir}/<file>"
#: (core/verify_run.mojo `_package_value`)
comptime VERIFY_MODELS_MARK = "{models_dir}/"
#: the prefix of a lane's text value that stands for the BYTES of a scratch file (lane w863): "{verify_bytes}/<file>"
comptime VERIFY_BYTES_MARK = "{verify_bytes}/"


def verify_scratch_dir() raises -> String:
    """This process's scratch directory, made at its first use."""
    var raw = getenv("TMPDIR", "/tmp")
    var end = raw.byte_length()
    var raw_bytes = raw.as_bytes()
    while end > 1 and raw_bytes[end - 1] == UInt8(ord("/")):  # small-loop(trailing slashes of one path)
        end -= 1
    var base = String(raw[byte=0:end])
    var directory = base + "/mojolearn-verify-" + String(Int(external_call["getpid", c_int]()))
    if not isdir(directory):
        mkdir(directory, 0o700)
    return directory^


def verify_scratch_text(text: String) raises -> String:
    """`text` with a leading "{verify_dir}" replaced by this process's scratch directory, any other text as it is."""
    if not text.startswith(VERIFY_DIR_MARK):
        return text.copy()
    var rest = String(text[byte = VERIFY_DIR_MARK.byte_length() : text.byte_length()])
    return verify_scratch_dir() + rest


def verify_scratch_bytes_text(text: String) raises -> String:
    """The contents of the scratch file that `text`, "{verify_bytes}/<file>", names (lane w863): a file the lane or an
    earlier call of it wrote, its bytes as they are (a JSON checkpoint; an ONNX model, which is no UTF-8)."""
    var name = String(text[byte = VERIFY_BYTES_MARK.byte_length() : text.byte_length()])
    var bytes = List[UInt8]()
    with open(verify_scratch_dir() + "/" + name, "r") as fh:
        bytes = fh.read_bytes()
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def verify_scratch_write(name: String, bytes: List[UInt8]) raises -> String:
    """Write `bytes` to file `name` of the scratch directory; its path."""
    var path = verify_scratch_dir() + "/" + name
    with open(path, "w") as fh:
        fh.write_bytes(Span(bytes))
    return path^


def verify_scratch_remove(paths: List[String]):
    """Remove the files a lane wrote (a missing one is left alone); never raises."""
    for k in range(len(paths)):  # small-loop(the files of one lane: one or two)
        try:
            remove(paths[k])
        except:
            pass
