# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE THE CATALOG IS, and its files read (docs/families/catalog.md "Where it is"). The catalog is a directory of data files
the package ships (tools/ops/gen_catalog.py, gen_catalog_languages.py write it); no library compiles any of it.

Serial by nature: a few file tests and one or two files a call. No state."""
from std.os import getenv
from std.os.path import exists
from core.host_file_read import host_file_bytes
# the packaged files' own lookup (core/package_models.mojo `package_model_path`): its directory part, its count of ancestors
from core.package_models import _parent, _CHECKOUT_LEVELS
from core.package_version_read import library_file_path
from core.text_utf8 import text_of_file

#: the file every catalog has
comptime CATALOG_INDEX_FILE = "index.tsv"
#: a checkout's catalog, below an ancestor of a library built in the checkout: with what is built, and not in the Python package's
#: directory, whose *.py files are the verify harness's key (tools/release_changed.py): a recipe is a .py file
comptime _CHECKOUT_CATALOG = "/build/catalog"


def _holds(directory: String) -> Bool:
    return directory.byte_length() > 0 and exists(directory + "/" + CATALOG_INDEX_FILE)


def catalog_directory(given: String) raises -> String:
    """THE CATALOG'S DIRECTORY: `given` when a call names one; else $MOJOLEARN_CATALOG_DIR when it is set (only there); else the
    first that holds an index of
      1. <the library's directory>/catalog;
      2. <the library's directory>/../catalog: beside the package's models directory;
      3. $MOJOLEARN_MODELS_DIR/../catalog: a GPU library unpacked into a cache has no package around it, and its package
         names the models directory (core/package_models.mojo);
      4. <an ancestor of the library's directory>/build/catalog: a library built in a checkout.
    Refused in words when none does. Once a call."""
    if given.byte_length() > 0:
        if _holds(given):
            return given.copy()
        raise Error("ValueError: mojolearn.catalog: the directory " + given + " holds no " + CATALOG_INDEX_FILE)
    var named = String(getenv("MOJOLEARN_CATALOG_DIR", ""))
    if named.byte_length() > 0:
        if _holds(named):
            return named^
        raise Error("RuntimeError: mojolearn.catalog: the directory " + named + ", which MOJOLEARN_CATALOG_DIR names, holds no "
                    + CATALOG_INDEX_FILE)
    var lib = _parent(library_file_path())
    var package = _parent(lib)
    if lib.byte_length() > 0:
        var beside = lib + "/catalog"
        if _holds(beside):
            return beside^
        var around = package + "/catalog"
        if _holds(around):
            return around^
    var models = _parent(String(getenv("MOJOLEARN_MODELS_DIR", "")))
    if models.byte_length() > 0:
        var sibling = models + "/catalog"
        if _holds(sibling):
            return sibling^
    var up = lib.copy()
    for _ in range(_CHECKOUT_LEVELS):  # small-loop(the library directory's ancestors: six at most)
        if up.byte_length() == 0 or up == "/":
            break
        var candidate = up + _CHECKOUT_CATALOG
        if _holds(candidate):
            return candidate^
        up = _parent(up)
    raise Error("RuntimeError: mojolearn.catalog: this package's catalog is not beside its library ("
                + (package + "/catalog" if lib.byte_length() > 0 else String("this library's own file could not be located"))
                + "): reinstall the package, or set MOJOLEARN_CATALOG_DIR to the directory that holds " + CATALOG_INDEX_FILE)


def _whole(text: String, path: String) raises:
    """A text answer ends at a zero byte: a file that holds one is refused, never cut."""
    var bytes = text.as_bytes()
    for i in range(len(bytes)):  # small-loop(one file's bytes, once a call)
        if bytes[i] == 0:
            raise Error("ValueError: mojolearn.catalog: " + path + " holds a zero byte: it is not a text file")


def catalog_text(path: String) raises -> String:
    """The whole file at `path` as text, checked as UTF-8."""
    var bytes = host_file_bytes(path)
    var text = text_of_file(bytes, path, "the catalog's file")
    _whole(text, path)
    return text^


def catalog_piece(path: String, first: Int, count: Int) raises -> String:
    """`count` bytes of the file at `path` from byte `first`, one JSON object, its line's end left out (one open, one seek, one
    read). Refused when they are no object: the index and the file are then not of one catalog."""
    if not exists(path):
        raise Error("RuntimeError: mojolearn.catalog: " + path + " is missing: reinstall the package")
    var bytes = List[UInt8]()
    if first >= 0 and count > 0:
        with open(path, "r") as fh:
            if first > 0:
                _ = fh.seek(first)
            bytes = fh.read_bytes(count)
    while len(bytes) > 0 and (bytes[len(bytes) - 1] == 10 or bytes[len(bytes) - 1] == 13):  # small-loop(one line's end)
        _ = bytes.pop()
    if len(bytes) < 2 or bytes[0] != UInt8(ord("{")) or bytes[len(bytes) - 1] != UInt8(ord("}")):
        raise Error("RuntimeError: mojolearn.catalog: byte " + String(first) + " of " + path
                    + " does not begin the entry the index says: the catalog's files are not of one build; reinstall the package")
    var text = text_of_file(bytes, path, "the catalog's entry")
    _whole(text, path)
    return text^
