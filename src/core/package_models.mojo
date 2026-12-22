# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PACKAGED MODEL FILES (lane w526, 2026-12-21; a product module since lane w620c, 2026-12-23): the pretrained
networks the package ships in its models directory (MNIST-12, MobileNet V3 Small, BERT-Tiny: the catalog's verified
entries, transformer/model_catalog.json "package" "file"), found at run time, never embedded in a compiled library.

`package_model_path` is the ONE resolver: the core verify's packaged models (core/verify_scratch.mojo
`verify_scratch_text`'s "{models_dir}/", core/verify_run.mojo, core/verify_data.mojo) and the public
`models.verify_catalog_entry` with no `source` (autograd/hf_catalog_verify.mojo: the catalog entry's packaged file,
so every language reaches a packaged model by its catalog name) call it, and `package_model_or_path` (audit w632a:
import_model's and importers.onnx.read's bare packaged file name, the catalog's import line). It was core/verify_scratch.mojo
`verify_models_path`, a verify module, which a product unit must not import (AGENTS.md part 5, "Compilation and
verification are untangled"): moved here whole, the verify modules import it from here.

Serial by nature: a few file tests per call that names a packaged model, once per call, never in a loop."""
from std.os import getenv
from std.os.path import exists
from core.package_version_read import library_file_path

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


def package_model_path(name: String) raises -> String:
    """THE PACKAGED MODEL FILE `name`: the first that exists of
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
    words, naming every place tried, when none holds it. Once per packaged file per call, never in a loop."""
    var given = String(getenv("MOJOLEARN_MODELS_DIR", ""))
    if given.byte_length() > 0:
        var named = given + "/" + name
        if exists(named):
            return named^
        raise Error("RuntimeError: the packaged model " + name + " is not at " + named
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
    raise Error("RuntimeError: the packaged model " + name + " is not in the package's models directory ("
        + (tried if tried.byte_length() > 0 else String("this library's own file could not be located"))
        + "; no checkout's packaged models directory above it holds it either): reinstall the package, or "
        + "set MOJOLEARN_MODELS_DIR to the directory that holds it")


def package_model_or_path(path: String) -> String:
    """THE FILE A MODEL PATH NAMES (audit w632a, 2026-12-23): `path` itself when it is a file, or when it names a
    directory part (a '/'), or is empty; else, a bare file name that no file of the working directory holds, the
    packaged model of that name (`package_model_path`) when the package ships one, so the catalog's own import line
    `mojolearn.import_model('mnist-12-opset13.onnx')` (transformer/model_catalog.json "import") reads the packaged file
    in every language and from any working directory; else `path` unchanged, so the reader's own refusal (Python's
    FileNotFoundError words) names what was given. import_model's and importers.onnx.read's source path
    (autograd/import_entry_nn2b2.mojo). Once per call, never in a loop."""
    if path.byte_length() == 0 or path.find("/") >= 0 or exists(path):
        return path.copy()
    try:
        return package_model_path(path)
    except:
        return path.copy()
