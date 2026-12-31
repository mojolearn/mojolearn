# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""INSTALLED: what the package is: installed.json, the library's own report beside it, and whether the two are of one build.

HOW THEY ARE COMPARED. The library says what it is in its runtime report (core/runtime_fn_entry.mojo `runtime_report_json`:
mojolearn.runtime_report()); every member that installed.json has under the same name must have the same value, and installed.json's
"package_version" must be the report's "version". No word is named here but those two, so a word both come to state is compared with no
change here. The report is asked, and the hash of the library's description is not read by a second reader: tools/ops/capi_split.py
KEY_SCHEMA_MODULE lists the readers a verify key may leave that word out under, and the report is one of them.

Serial by nature: a document of a few hundred bytes a call. No state."""
from core.native_json_value import (
    JSON_ARRAY, JSON_NULL, JSON_OBJECT, JSON_STRING, JsonDoc, json_add_array, json_add_bool, json_add_string, json_count, json_item,
    json_kind, json_member, json_push, json_put, json_string,
)
from core.runtime_fn_entry import runtime_report_json
from catalog.describe import catalog_json, catalog_json_text
from catalog.kept import CATALOG_INSTALLED_FILE
from catalog.place import catalog_text

comptime _FILE = CATALOG_INSTALLED_FILE


def _scalar(doc: JsonDoc, node: Int) raises -> String:
    """A value as a line says it: a text without its quotes, anything else as JSON writes it."""
    if json_kind(doc, node) == JSON_STRING:
        return json_string(doc, node)
    return catalog_json_text(doc, node)


def _lines(doc: JsonDoc, node: Int, before: String, mut text: String) raises:
    """An object's members a line each, "name: value"; an inner object's as "outer.name", a list's values after commas. What is null
    or empty is left out."""
    for k in range(json_count(doc, node)):  # small-loop(one document's members)
        var name = before + doc.names[node][k]
        var value = json_item(doc, node, k)
        var kind = json_kind(doc, value)
        if kind == JSON_OBJECT:
            _lines(doc, value, name + ".", text)
            continue
        var said = String("")
        if kind == JSON_ARRAY:
            for j in range(json_count(doc, value)):  # small-loop(one list's values)
                if j > 0:
                    said += ", "
                said += _scalar(doc, json_item(doc, value, j))
        elif kind != JSON_NULL:
            said = _scalar(doc, value)
        if said.byte_length() == 0:
            continue
        if text.byte_length() > 0:
            text += "\n"
        text += name + ": " + said


def catalog_agrees(mut doc: JsonDoc, stated: Int, library: Int, differ: Int) raises -> Bool:
    """Whether the catalog's document `stated` and the library's report `library` say the same of what both say; each member that
    does not agree is added to the array `differ`. Two documents with nothing in common do not agree."""
    var compared = 0
    var agree = True
    for k in range(json_count(doc, library)):  # small-loop(one report's members)
        var name = doc.names[library][k].copy()
        if name == "version":
            name = String("package_version")
        var other = json_member(doc, stated, name)
        if other < 0:
            continue
        compared += 1
        # (a number and the same number in quotes are one value; true, false and null have no text and differ by their kinds)
        var own = json_item(doc, library, k)
        if doc.text[other] != doc.text[own] or (doc.text[own].byte_length() == 0 and json_kind(doc, other) != json_kind(doc, own)):
            agree = False
            var word = json_add_string(doc, name)
            json_push(doc, differ, word)
    return agree and compared > 0


def catalog_installed(directory: String, as_json: Bool) raises -> String:
    """installed.json's members, then "library", the library's own report, "catalog_matches_library", and "differs_in", the names of
    what the two say differently. A line each, or `as_json` the document."""
    var doc = JsonDoc()
    var root = catalog_json(doc, catalog_text(directory + "/" + _FILE), _FILE)
    if json_kind(doc, root) != JSON_OBJECT:
        raise Error("ValueError: mojolearn.catalog.installed: " + directory + "/" + _FILE + " holds no JSON object")
    var library = catalog_json(doc, runtime_report_json(), "the library's report")
    var differ = json_add_array(doc)
    var agree = catalog_agrees(doc, root, library, differ)
    json_put(doc, root, "library", library)
    var word = json_add_bool(doc, agree)
    json_put(doc, root, "catalog_matches_library", word)
    json_put(doc, root, "differs_in", differ)
    if as_json:
        return catalog_json_text(doc, root)
    var text = String("")
    _lines(doc, root, "", text)
    return text^
