# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DESCRIBE: the entry of one operation, read from its shard by the index's offset, with one language's view of it beside; and
EXAMPLE: a recipe's file, the short program an entry holds, or the one a view's calls make.

A LANGUAGE IS DATA: languages.tsv lists them, languages/<language>/language.json says what holds for every operation of one, and its
index.tsv where the line of what it spells for one operation alone is (tools/ops/adapter_templates/views.py). No language's name is
written here but `SHARED_LANGUAGE`, the one the entries' own examples and the recipes are in first.

Serial by nature: one entry of a few thousand bytes a call. No state."""
from std.os.path import exists
from core.native_json_value import (
    JSON_ARRAY, JSON_STRING, JsonDoc, json_item, json_count, json_kind, json_member, json_parse, json_string, json_write,
)
from core.near_word import word_distance
from core.numeric_profile_table import np_json_text
from core.text_utf8 import text_of_file
from catalog.kept import CatalogIndex
from catalog.place import catalog_piece, catalog_text
from catalog.search import SCORE_KEYWORD, SCORE_NAME, _names
from catalog.shape_expression import is_shape_expression
from catalog.table import TsvTable, text_words, tsv_read, words_scored

#: the language of the shared entries' examples, and of a recipe whose row names none
comptime SHARED_LANGUAGE = "python"
#: how many near names a refusal lists
comptime _NEAR = 5


def catalog_json(mut doc: JsonDoc, text: String, what: String) raises -> Int:
    """A JSON text's root node in `doc`; refused naming `what`."""
    var view = text.as_bytes()
    var bytes = List[UInt8](capacity=max(len(view), 1))
    for i in range(len(view)):  # small-loop(one entry's bytes)
        bytes.append(view[i])
    try:
        return json_parse(doc, bytes)
    except problem:
        raise Error("ValueError: mojolearn.catalog: " + what + ": " + String(problem))


def catalog_json_text(doc: JsonDoc, node: Int) raises -> String:
    """A node as indented JSON."""
    var bytes = List[UInt8]()
    json_write(doc, node, bytes)
    return text_of_file(bytes, "mojolearn.catalog", "the answer")


# ---- the operation


def _last_part(path: String) -> String:
    var dot = path.rfind(".")
    return String(path[byte=dot + 1:path.byte_length()])


def _nearest(index: TsvTable, path: String) -> String:
    """The operations whose own names are nearest to that of `path`, as "a, b, c": the least distance first, then those of the same
    domain, then by path. A refusal's words, once."""
    var path_at = index.column("path")
    var domain_at = index.column("domain")
    var dot = path.find(".")
    var domain = String(path[byte=0:dot]) if dot > 0 else String("")
    var name = _last_part(path)
    var rows = List[Int]()
    var keys = List[Int]()
    for r in range(index.rows):  # small-loop(the operations, on a refusal)
        var key = 2 * word_distance(name, _last_part(index.cell(r, path_at))) + (0 if index.cell_is(r, domain_at, domain) else 1)
        var at = len(rows)
        while at > 0 and (keys[at - 1] > key or (keys[at - 1] == key and index.cell_before(r, rows[at - 1], path_at))):  # small-loop(five)
            at -= 1
        if at < _NEAR:
            rows.insert(at, r)
            keys.insert(at, key)
            if len(rows) > _NEAR:
                _ = rows.pop()
                _ = keys.pop()
    var text = String("")
    for k in range(len(rows)):  # small-loop(five)
        if k > 0:
            text += ", "
        text += index.cell(rows[k], path_at)
    return text^


def _row_of(table: TsvTable, column: Int, wanted: String) -> Int:
    """The first row whose cell is `wanted`, -1 for none."""
    for r in range(table.rows):  # small-loop(a few thousand names, once a call)
        if table.cell_is(r, column, wanted):
            return r
    return -1


def row_known_as(index: TsvTable, path: String) -> Int:
    """The row of the operation `path`; else of the object that a Session makes, or calls a method of, by that path, which is the
    object's own there (bayesopt.posterior is bayesopt.SingleTaskGP's) and stands among its line's keywords; -1 for none."""
    var row = _row_of(index, index.column("path"), path)
    var dot = path.find(".")
    if row >= 0 or dot < 1:
        return row
    var domain_at = index.column("domain")
    var keywords_at = index.column("keywords")
    var domain = String(path[byte=0:dot])
    var word = " " + path + " "
    for r in range(index.rows):  # small-loop(a few thousand names, for a path that is no line's own)
        if index.cell_is(r, domain_at, domain) and (" " + index.cell(r, keywords_at) + " ").find(word) >= 0:
            return r
    return -1


def _entry(held: CatalogIndex, row: Int) raises -> String:
    """The shared entry of the index's row: its line of the shard."""
    return catalog_piece(held.directory + "/shards/" + held.index.cell(row, held.index.column("shard")),
                         held.index.number(row, held.index.column("offset"), "index.tsv"),
                         held.index.number(row, held.index.column("length"), "index.tsv"))


# ---- the language


def language_known(directory: String, language: String) raises:
    """Refuses a language that languages.tsv does not list, with those it does. A catalog without that file (gen_catalog.py's alone)
    knows none and refuses none: its answer says that it has no views of it (`_lacking`)."""
    var path = directory + "/languages.tsv"
    if not exists(path):
        return
    var known: List[String] = ["name"]
    var languages = tsv_read(path, known)
    var name_at = languages.column("name")
    if _row_of(languages, name_at, language) < 0:
        raise Error("ValueError: mojolearn.catalog: no language is named '" + language + "': the languages are "
                    + _names(languages, name_at))


def _views_carried(held: CatalogIndex, language: String) -> Bool:
    """Whether this package has the language's views: each language's own package has its own, the native archive has all."""
    return exists(held.directory + "/languages/" + language + "/index.tsv")


def _lacking(held: CatalogIndex, language: String) -> String:
    """Why the language has no view of an operation: it does not offer it, or this package does not carry its views."""
    if _views_carried(held, language):
        return "not available in " + language
    return "this package has no views of " + language + ", which the native archive of this version has"


def _conventions(held: CatalogIndex, language: String) raises -> String:
    """What holds for every operation of the language: its language.json, one JSON object without its line's end; "" for none."""
    var path = held.directory + "/languages/" + language + "/language.json"
    if not exists(path):
        return String("")
    var text = catalog_text(path)
    var end = text.byte_length()
    if text.endswith("\n"):
        end -= 1
    return String(text[byte=0:end])


def _view(held: CatalogIndex, row: Int, path: String, language: String) raises -> String:
    """What the language spells for the operation `path` (the index's `row`) alone, "" where it does not have it."""
    if not _views_carried(held, language):
        return String("")
    var home = held.directory + "/languages/" + language
    var known: List[String] = ["path", "offset", "length"]
    var places = tsv_read(home + "/index.tsv", known)
    var at = _row_of(places, places.column("path"), path)
    if at < 0:
        return String("")
    return catalog_piece(home + "/" + held.index.cell(row, held.index.column("domain")) + ".jsonl",
                         places.number(at, places.column("offset"), language + "/index.tsv"),
                         places.number(at, places.column("length"), language + "/index.tsv"))


def _has_expression(text: String) -> Bool:
    """Whether an entry says a shape or a truth by an expression (catalog/shape_expression.mojo)."""
    if text.find('"must":"') >= 0:
        return True
    var at = text.find('"rule":"')
    while at >= 0:  # small-loop(one entry's rules)
        var first = at + 8
        var last = text.find('"', first)
        if last < 0:
            return False
        if is_shape_expression(String(text[byte=first:last])):
            return True
        at = text.find('"rule":"', last)
    return False


def _with_shape_words(held: CatalogIndex, text: String) raises -> String:
    """The entry `text` with a member more, "shape_words": what each rule, operator and function that its shapes name means, by the catalog's one
    table of them (shape_words.tsv); as it is where it names none, or the catalog has no such table."""
    var path = held.directory + "/shape_words.tsv"
    if not exists(path):
        return text.copy()
    var known: List[String] = ["word", "kind", "meaning"]
    var words = tsv_read(path, known)
    var kind_at = words.column("kind")
    var said = String("")
    var expressed = _has_expression(text)
    for r in range(words.rows):  # small-loop(some eighty words)
        var word = words.cell(r, words.column("word"))
        var used = False
        if words.cell_is(r, kind_at, "rule"):
            used = text.find('"rule":"' + word + '"') >= 0
        elif words.cell_is(r, kind_at, "form"):
            used = text.find("[" + word) >= 0
        elif words.cell_is(r, kind_at, "expression"):
            used = expressed
        elif words.cell_is(r, kind_at, "function"):  # ("len()": an expression calls it as "len(")
            used = expressed and text.find(String(word[byte=0:word.byte_length() - 1])) >= 0
        else:
            used = text.find("," + word + ":") >= 0 or text.find("[" + word + ":") >= 0
        if used:
            said += (", " if said.byte_length() > 0 else "") + np_json_text(word) + ": " + np_json_text(words.cell(r, words.column("meaning")))
    if said.byte_length() == 0:
        return text.copy()
    return String(text[byte=0:text.byte_length() - 1]) + ', "shape_words": {' + said + "}}"


def _or_null(text: String) -> String:
    """A JSON text, null for ""."""
    if text.byte_length() == 0:
        return String("null")
    return text.copy()


def catalog_describe(held: CatalogIndex, path: String, language: String, as_json: Bool) raises -> String:
    """The operation's entry as JSON, on one line `as_json`, else a member a line, with what the words of its shapes mean
    (`_with_shape_words`). With a language, three members more: "language",
    its name; "view", what it spells for this operation alone; "conventions", what holds for every operation of it. Where it has no
    view, "view" is null and a fourth, "note", says why; "conventions" is null where the package has none of that language. A path that
    only a Session calls answers the entry of the object it is a method of."""
    var row = row_known_as(held.index, path)
    if row < 0:
        raise Error("ValueError: mojolearn.catalog.describe: no operation is named '" + path + "': the nearest are "
                    + _nearest(held.index, path) + "; mojolearn.catalog.search finds one by words")
    if language.byte_length() > 0:
        language_known(held.directory, language)
    var text = _with_shape_words(held, _entry(held, row))
    if language.byte_length() > 0:
        var view = _view(held, row, held.index.cell(row, held.index.column("path")), language)
        var joined = String(text[byte=0:text.byte_length() - 1]) + ', "language": ' + np_json_text(language) + ', "view": '
        joined += _or_null(view) + ', "conventions": ' + _or_null(_conventions(held, language))
        if view.byte_length() == 0:
            joined += ', "note": ' + np_json_text(_lacking(held, language))
        text = joined + "}"
    if as_json:
        return text^
    var doc = JsonDoc()
    var root = catalog_json(doc, text, "the entry of " + path)
    return catalog_json_text(doc, root)


# ---- the example


struct _Example(Movable):
    """An example's name, title, language, file ("": it is an entry's own) and text."""

    var name: String
    var title: String
    var language: String
    var path: String
    var text: String

    def __init__(out self):
        self.name = String("")
        self.title = String("")
        self.language = String(SHARED_LANGUAGE)
        self.path = String("")
        self.text = String("")


def _filled(form: String, text: String) -> String:
    """`form` with its first "%s" replaced by `text`, as a text: a call may hold a percent sign of its own."""
    var at = form.find("%s")
    if at < 0:
        return form.copy()
    return String(form[byte=0:at]) + text + String(form[byte=at + 2:form.byte_length()])


def _view_program(view: String, conventions: String, what: String) raises -> String:
    """THE EXAMPLE OF AN OPERATION IN A LANGUAGE: the import, the construction, the call `run` and the call `keep` of its view, each in
    the statement the language's conventions give; "" where there is no call and no construction. (views.py `program` is the same rule.)"""
    if view.byte_length() == 0 or conventions.byte_length() == 0:
        return String("")
    var own = JsonDoc()
    var line = catalog_json(own, view, what)
    var words = JsonDoc()
    var said = catalog_json(words, conventions, "the conventions of the language, for " + what)
    var calls = json_member(own, line, "calls")
    var text = String("")
    var construct = json_member(own, line, "construct")
    if construct >= 0:
        text += "\n" + _filled(json_string(words, json_member(words, said, "make")), json_string(own, construct))
    var run = json_member(own, line, "run")
    if run >= 0:
        var call = json_string(own, json_member(own, calls, json_string(own, run)))
        text += "\n" + _filled(json_string(words, json_member(words, said, "run")), call)
    var keep = json_member(own, line, "keep")
    var kept = json_member(own, calls, json_string(own, keep) if keep >= 0 else String("call"))
    if kept >= 0:
        text += "\n" + _filled(json_string(words, json_member(words, said, "keep")), json_string(own, kept))
    if text.byte_length() == 0:
        return text^
    var named = json_member(own, line, "import")
    var brought = json_string(own, named) if named >= 0 else json_string(words, json_member(words, said, "import"))
    if brought.byte_length() == 0:
        return String(text[byte=1:text.byte_length()])
    return brought + text


def _program(text: String, what: String) raises -> String:
    """The member "example" of an entry: a text, or a list of its lines; "" for none."""
    if text.byte_length() == 0:
        return String("")
    var doc = JsonDoc()
    var root = catalog_json(doc, text, what)
    var node = json_member(doc, root, "example")
    if json_kind(doc, node) == JSON_STRING:
        return json_string(doc, node)
    var lines = String("")
    if json_kind(doc, node) == JSON_ARRAY:
        for k in range(json_count(doc, node)):  # small-loop(one example's lines)
            if k > 0:
                lines += "\n"
            lines += json_string(doc, json_item(doc, node, k))
    return lines^


def _of_operation(held: CatalogIndex, path: String, language: String, mut found: _Example) raises -> Bool:
    """The example of the operation `path`: the language's own, else the shared one. False when there is no such operation, or it has
    none."""
    var row = _row_of(held.index, held.index.column("path"), path)
    if row < 0:
        return False
    # (the shared example is a whole one, a recipe's or the doc's, in the shared language: a view's own there only for want of it)
    var shared = language.byte_length() == 0 or language == SHARED_LANGUAGE
    if shared:
        found.text = _program(_entry(held, row), "the entry of " + path)
    if language.byte_length() > 0 and found.text.byte_length() == 0:
        found.text = _view_program(_view(held, row, path, language), _conventions(held, language),
                                   "the " + language + " view of " + path)
        if found.text.byte_length() > 0:
            found.language = language.copy()
    if found.text.byte_length() == 0 and not shared:
        found.text = _program(_entry(held, row), "the entry of " + path)
    found.name = path.copy()
    found.title = held.index.cell(row, held.index.column("summary"))
    return found.text.byte_length() > 0


def _recipe_like(recipes: TsvTable, query: String) -> Int:
    """The first recipe that holds most of the question's words, by the search's score (a word of its name 10, of its title or its
    keywords 4; equal ones by name), -1 for none."""
    var wanted = text_words(query)
    var best = List[Int](length=len(wanted), fill=0)
    var columns = len(recipes.names)
    var name_at = recipes.column("name")
    var title_at = recipes.column("title")
    var keywords_at = recipes.column("keywords")
    var top = 0
    var at = -1
    for r in range(recipes.rows):  # small-loop(the recipes: about a hundred)
        for k in range(len(wanted)):  # small-loop(the question's words)
            best[k] = 0
        var cell = r * columns
        words_scored(recipes.text, recipes.starts[cell + name_at], recipes.ends[cell + name_at], wanted, SCORE_NAME, best)
        words_scored(recipes.text, recipes.starts[cell + title_at], recipes.ends[cell + title_at], wanted, SCORE_KEYWORD, best)
        words_scored(recipes.text, recipes.starts[cell + keywords_at], recipes.ends[cell + keywords_at], wanted, SCORE_KEYWORD, best)
        var score = 0
        for k in range(len(wanted)):  # small-loop(the question's words)
            score += best[k]
        if score > top or (score == top and at >= 0 and recipes.cell_before(r, at, name_at)):
            top = score
            at = r
    return at


def _of_recipe(directory: String, recipes: TsvTable, like: Int, language: String, mut found: _Example) raises:
    """The recipe of row `like`: its file in the language when it has one, else its first row's."""
    var name_at = recipes.column("name")
    var language_at = recipes.column("language")
    var name = recipes.cell(like, name_at)
    var row = _row_of(recipes, name_at, name)
    if language.byte_length() > 0 and language_at >= 0:
        for r in range(recipes.rows):  # small-loop(the recipes)
            if recipes.cell_is(r, name_at, name) and recipes.cell_is(r, language_at, language):
                row = r
                break
    found.name = name^
    found.title = recipes.cell(row, recipes.column("title"))
    if language_at >= 0:
        found.language = recipes.cell(row, language_at)
    found.path = recipes.cell(row, recipes.column("path"))
    found.text = catalog_text(directory + "/" + found.path)


def _comment(held: CatalogIndex, language: String, text: String) raises -> String:
    """`text` as a comment line of the language, "# ..." where the package does not say how that language writes one."""
    var conventions = _conventions(held, language)
    var form = String("")
    if conventions.byte_length() > 0:
        var doc = JsonDoc()
        var root = catalog_json(doc, conventions, "the conventions of " + language)
        form = json_string(doc, json_member(doc, root, "comment"))
    if form.byte_length() == 0:
        form = String("# %s")
    return _filled(form, text)


def catalog_example(held: CatalogIndex, query: String, language: String, as_json: Bool) raises -> String:
    """The recipe of that name; else the example of the operation of that path; else the recipe that holds most of the question's
    words. Its text as the file is less its last line's end, or, `as_json`, {name, title, language, path, text}. Where it is not in the
    language asked for, the text begins with a line that says so, a comment of the language it is in, and the JSON has "note"."""
    if language.byte_length() > 0:
        language_known(held.directory, language)
    var known: List[String] = ["name", "title", "keywords", "path"]
    var file = held.directory + "/recipes.tsv"
    var recipes = TsvTable()
    if exists(file):
        recipes = tsv_read(file, known)
    var found = _Example()
    var like = _row_of(recipes, recipes.column("name"), query) if recipes.rows > 0 else -1
    if like >= 0 or not _of_operation(held, query, language, found):
        if like < 0 and recipes.rows > 0:
            like = _recipe_like(recipes, query)
        if like < 0:
            raise Error("ValueError: mojolearn.catalog.example: no recipe and no operation's example matches '" + query
                        + "': mojolearn.catalog.search finds an operation by words")
        _of_recipe(held.directory, recipes, like, language, found)
    var note = String("")
    if language.byte_length() > 0 and found.language != language:
        # (a recipe has no file in that language; an operation has no view here)
        note = _lacking(held, language) if found.path.byte_length() == 0 else String("not available in ") + language
        note += ": this one is in " + found.language
    if not as_json:
        # (a printed text gets a line's end after it: with the file's own last one left out, what is printed is the file)
        var end = found.text.byte_length()
        if found.text.endswith("\n"):
            end -= 1
        var program = String(found.text[byte=0:end])
        if note.byte_length() > 0:
            return _comment(held, found.language, note) + "\n" + program
        return program^
    var text = '{"name": ' + np_json_text(found.name) + ', "title": ' + np_json_text(found.title)
    text += ', "language": ' + np_json_text(found.language) + ', "path": '
    text += np_json_text(found.path) if found.path.byte_length() > 0 else String("null")
    text += ', "text": ' + np_json_text(found.text)
    if note.byte_length() > 0:
        text += ', "note": ' + np_json_text(note)
    text += "}"
    return text^
