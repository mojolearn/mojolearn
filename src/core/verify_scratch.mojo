# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE VERIFY'S SCRATCH DIRECTORY (lane integ2, 2026-12-07: misc-a2 W-VERIFY-SAVE, lm1b W-V2): one directory per
verify process under the temporary directory ($TMPDIR, else /tmp): `mojolearn-verify-<pid>`, made at its first use. A
lane that needs a file (a make saved by the core's own save body, whose path is the function's value; a text value
that starts "{verify_dir}") writes it there; the lane removes the files it wrote after its call. Two verify processes
never share one (the process id); a later run of the same process reuses it.

THE PACKAGED MODELS (lane w526, 2026-12-21): a lane's text value that starts "{models_dir}/" names a model file the
package ships in its models directory (MNIST-12, MobileNet V3 Small, BERT-Tiny), found at run time by
`verify_models_path`: never written here, never removed, and never embedded in a compiled library.

Serial by nature: a few small files per lane run, never in a loop of the product."""
from std.os import getenv, mkdir, remove
from std.os.path import isdir, exists
from std.ffi import c_int, external_call
from core.package_version_read import library_file_path

#: the prefix of a lane's text value that names a file of the scratch directory (lm1b W-V2)
comptime VERIFY_DIR_MARK = "{verify_dir}"
#: the prefix of a lane's text value that names a packaged model file (lane w526): "{models_dir}/<file>"
comptime VERIFY_MODELS_MARK = "{models_dir}/"
#: a checkout's models directory, below an ancestor of a library built in the checkout (build/capi, a check's run
#: directory, a fault arm's scratch worktree), and how many ancestors are tried
comptime _CHECKOUT_MODELS = "/python_capi/mojolearn_capi/models/"
comptime _CHECKOUT_LEVELS = 6


def _parent(path: String) -> String:
    """The directory part of `path` ("" when it has none)."""
    var slash = path.rfind("/")
    if slash < 0:
        return String("")
    if slash == 0:
        return String("/")
    return String(path[byte=0:slash])


def verify_models_path(name: String) raises -> String:
    """THE PACKAGED MODEL FILE `name` (lane w526): the first that exists of
      1. $MOJOLEARN_MODELS_DIR/<name>, when the variable is set (only there: the directory named is the one read). The
         Python package sets it at import to its own mojolearn/models unless it is set (audit w526a: a GPU set it
         unpacks into the per-user cache, the temporary directory or MOJOLEARN_UNPACK_DIR has no models beside it), and
         the Julia package when it joins GPU artifacts into a directory of links;
      2. <the library's directory>/../models/<name>: the package's own layout everywhere it ships the library, the
         Python package (mojolearn/lib beside mojolearn/models), the native archive (mojolearn-<version>/lib beside
         mojolearn-<version>/models, which the R, Go, Rust, C++, Lean and Mojo packages and Julia's artifact unpack),
         the MATLAB toolbox (lib/<arch> beside lib/models) and the Homebrew keg (lib beside the prefix's models);
      3. <an ancestor of the library's directory>/python_capi/mojolearn_capi/models/<name>: a library built in a
         checkout (build/capi), the checkout's committed copy.
    The library is the file this code was loaded from (core/package_version_read.mojo `library_file_path`). Refused in
    words, naming every place tried, when none holds it. Once per packaged file per lane run, never in a loop."""
    var given = String(getenv("MOJOLEARN_MODELS_DIR", ""))
    if given.byte_length() > 0:
        var named = given + "/" + name
        if exists(named):
            return named^
        raise Error("RuntimeError: verify: the packaged model " + name + " is not at " + named
            + " (the directory MOJOLEARN_MODELS_DIR names: yours, or the package's own models directory, which the "
            + "Python package and the Julia package name there unless you did): reinstall the package, or set "
            + "MOJOLEARN_MODELS_DIR to the directory that holds it")
    var tried = String("")
    var lib = _parent(library_file_path())
    if lib.byte_length() > 0:
        var beside = _parent(lib) + "/models/" + name
        if exists(beside):
            return beside^
        tried = beside.copy()
        var up = lib.copy()
        for _ in range(_CHECKOUT_LEVELS):  # small-loop(the library directory's ancestors: six at most)
            var candidate = up + _CHECKOUT_MODELS + name
            if exists(candidate):
                return candidate^
            if up == "/" or up.byte_length() == 0:
                break
            up = _parent(up)
    raise Error("RuntimeError: verify: the packaged model " + name + " is not in the package's models directory ("
        + (tried if tried.byte_length() > 0 else String("this library's own file could not be located"))
        + "; a checkout's python_capi/mojolearn_capi/models above it holds none either): reinstall the package, or "
        + "set MOJOLEARN_MODELS_DIR to the directory that holds it")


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
    """`text` with a leading "{verify_dir}" replaced by this process's scratch directory, a leading "{models_dir}/"
    by the packaged model's path (`verify_models_path`; lane w526), any other text as it is."""
    if text.startswith(VERIFY_MODELS_MARK):
        return verify_models_path(String(text[byte = VERIFY_MODELS_MARK.byte_length() : text.byte_length()]))
    if not text.startswith(VERIFY_DIR_MARK):
        return text.copy()
    var rest = String(text[byte = VERIFY_DIR_MARK.byte_length() : text.byte_length()])
    return verify_scratch_dir() + rest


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
