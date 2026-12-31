# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NATIVE COMMAND LINE'S ONE DISPATCHER: read the words against the command table (cli/cli_args.mojo), find the
core library (cli/cli_library.mojo), call the row's function by path, print the answer and give its status. It names no
command and decides nothing: the core runs and judges, this prints its lines, the same `python -m mojolearn` prints.

THE STATUS: the answer's own "exit"; 1 a refusal of the core or no library; 2 words this program does not know, or a
question the catalog refuses;
CLI_PACKED_STATUS a GPU library that is still packed in its wheel. The Python package's `mojolearn` unpacks it and runs the
command again (python_capi/mojolearn_diagnostics.py): it sets MOJOLEARN_CLI_PACKED_QUIET=1, and then the status alone is
given, so the one answer of the second run is all that is printed. `mojolearn --help` lists the statuses.
WHERE IT IS PRINTED: the answer on standard output; warnings and a refusal's words on standard error; with --json, a
refusal's JSON object on standard output too.

Serial by nature: one call and its answer (what the call runs in parallel is the core's)."""
from std.os import getenv
from std.sys import stderr
from core.native_json_value import (
    JsonDoc, JSON_ARRAY, JSON_NUMBER, JSON_OBJECT, JSON_STRING, json_parse, json_member, json_kind, json_count,
    json_item, json_string, json_number_int, json_write, json_add_object, json_add_array, json_add_string, json_add_int,
    json_add_bool, json_put, json_push,
)
from cli.cli_args import (
    cli_request, cli_help, cli_command_help, CliRequest, CLI_HELP, CLI_REFUSED, CLI_PACKED_STATUS,
)
from cli.cli_library import cli_find, cli_refusal_json, CliAnswer, CliLibrary, CliPlace
from cli.cli_table import (
    cli_table, cli_pieces, CliCommand, CLI_ACTION_FUNCTION, CLI_ACTION_COVERAGE, CLI_ACTION_ESTIMATOR,
)
from cli.commands_generated import cli_rows, CLI_VALUE_TEXT


def _print_text(text: String):
    """`text` as it is, ended by one line break."""
    if text.endswith("\n"):
        print(text, end="")
    else:
        print(text)


def _print_json(doc: JsonDoc, root: Int) raises:
    var bytes = List[UInt8]()
    json_write(doc, root, bytes)
    print(String(StringSlice(unsafe_from_utf8=Span(bytes))))


def _refused(status: Int, message: String, detail: String, json: Bool) -> Int:
    """A refusal said: its words on standard error, with `json` its object on standard output."""
    print(message, file=stderr)
    if json:
        print(detail)
    return status


def _sort_members(mut doc: JsonDoc, node: Int):
    """Every object under `node` with its members in the order of their names (Python's sort_keys). An insertion sort:
    the members of one object are few."""
    for i in range(json_count(doc, node)):  # small-loop(the members of one container)
        _sort_members(doc, json_item(doc, node, i))
    if json_kind(doc, node) != JSON_OBJECT:
        return
    for i in range(1, json_count(doc, node)):  # small-loop(the members of one object)
        var name = doc.names[node][i].copy()
        var child = doc.kids[node][i]
        var k = i
        while k > 0 and name < doc.names[node][k - 1]:  # small-loop(the members before it)
            doc.names[node][k] = doc.names[node][k - 1].copy()
            doc.kids[node][k] = doc.kids[node][k - 1]
            k -= 1
        doc.names[node][k] = name^
        doc.kids[node][k] = child


def _print_document(bytes: List[UInt8]) raises -> Int:
    """A JSON answer: a text as it is; an answer with "lines", those lines, its "exit" the status; any other document
    indented with its names in order."""
    var raw = bytes.copy()
    while len(raw) > 0 and raw[len(raw) - 1] == UInt8(0):  # small-loop(the NUL that ends a text)
        _ = raw.pop()
    var doc = JsonDoc()
    var root = json_parse(doc, raw)
    if json_kind(doc, root) == JSON_STRING:
        _print_text(json_string(doc, root))
        return 0
    var lines = json_member(doc, root, String("lines"))
    if json_kind(doc, lines) != JSON_ARRAY:
        _sort_members(doc, root)
        _print_json(doc, root)
        return 0
    if json_count(doc, lines) == 0:
        print("")  # (no lines are one empty line, as `python -m mojolearn` prints them)
    for i in range(json_count(doc, lines)):  # driver-loop: over the answer's lines (printed as they come)
        var line = json_item(doc, lines, i)
        if json_kind(doc, line) == JSON_STRING:
            print(doc.text[line])
        else:
            _print_json(doc, line)
    var code = json_member(doc, root, String("exit"))
    return json_number_int(doc, code) if json_kind(doc, code) == JSON_NUMBER else 0


def _print_coverage(library: CliLibrary, result: Int, columns: String, json: Bool) raises:
    """One line per row, "<column> <value>" for every column in the table's order; with `json` a list of objects."""
    var names = List[String]()
    var forms = List[String]()
    var cells = List[List[String]]()
    var stated = cli_pieces(columns, ";")
    for c in range(len(stated)):  # small-loop(the listing's columns)
        var pair = cli_pieces(stated[c], "=")
        names.append(pair[0].copy())
        forms.append(pair[1].copy())
        if pair[1] == "text":
            cells.append(library.texts(result, pair[0]))
            continue
        var words = List[String]()
        if pair[1].startswith("code:"):
            words = cli_pieces(String(pair[1][byte = 5 : pair[1].byte_length()]), "|")
        var numbers = library.whole_numbers(result, pair[0])
        var column = List[String](capacity=len(numbers))
        for i in range(len(numbers)):  # driver-loop: over the listing's rows
            var code = Int(numbers[i])
            if len(words) == 0:
                column.append(String("True") if code != 0 else String("False"))
            else:
                column.append(words[code].copy() if code >= 0 and code < len(words) else String(code))
        cells.append(column^)
    var rows = len(cells[0])
    var doc = JsonDoc()
    var array = json_add_array(doc)
    for i in range(rows):  # driver-loop: over the listing's rows (printed as they come)
        if json:
            var item = json_add_object(doc)
            for c in range(len(names)):  # small-loop(the listing's columns)
                var value: Int
                if forms[c] == "flag":
                    value = json_add_bool(doc, cells[c][i] == "True")
                else:
                    value = json_add_string(doc, cells[c][i])
                json_put(doc, item, names[c], value)
            json_push(doc, array, item)
            continue
        var line = String("")
        for c in range(len(names)):  # small-loop(the listing's columns)
            line += (String("") if c == 0 else String("  ")) + names[c] + " " + cells[c][i]
        print(line)
    if json:
        _print_json(doc, array)
    else:
        print("coverage: " + String(rows) + " rows")


def _filled(say: String, library: CliLibrary, result: Int, request: CliRequest) raises -> String:
    """`say` with each {name} the value given for it, and each {rows:field} the rows of that field of the answer."""
    var text = String("")
    var done = 0  # (what is filled in is never read again for places: a value may hold a brace)
    var start = say.find("{")
    while start >= 0:  # small-loop(the places of one sentence)
        var end = say.find("}", start)
        if end < 0:
            break
        var asked = String(say[byte = start + 1 : end])
        text += String(say[byte=done:start])
        if asked.startswith("rows:"):
            text += String(library.size(result, String(asked[byte = 5 : asked.byte_length()]))[0])
        else:
            var k = request.at(asked)
            if k >= 0 and request.kinds[k] == CLI_VALUE_TEXT:
                text += request.texts[k]
            elif k >= 0:
                text += String(request.integers[k])
        done = end + 1
        start = say.find("{", done)
    text += String(say[byte = done : say.byte_length()])
    return text^


def _no_library(place: CliPlace, json: Bool) -> Int:
    """Why there is no library to call, said (module note, THE STATUS: a caller that unpacks it wants the status alone)."""
    if place.packed and getenv("MOJOLEARN_CLI_PACKED_QUIET") == "1":
        return CLI_PACKED_STATUS
    return _refused(CLI_PACKED_STATUS if place.packed else 1, place.refusal,
                    cli_refusal_json(String("LIBRARY_NOT_FOUND"), place.refusal, place.searched), json)


def _version(json: Bool) raises -> Int:
    """The library in use: its version, its file and its schema hash. A library of another schema is described, not
    refused: this is what tells the two apart."""
    var place = cli_find(False)
    if place.path.byte_length() == 0:
        return _no_library(place, json)
    if place.note.byte_length() > 0:
        print(place.note, file=stderr)
    var library = CliLibrary(place.path)
    var version = library.version()
    var schema = library.schema_hash()
    if json:
        var doc = JsonDoc()
        var root = json_add_object(doc)
        var version_node = json_add_string(doc, version)
        json_put(doc, root, String("version"), version_node)
        var path_node = json_add_string(doc, library.path)
        json_put(doc, root, String("library"), path_node)
        var schema_node = json_add_int(doc, schema)
        json_put(doc, root, String("schema_hash"), schema_node)
        _print_json(doc, root)
        return 0
    print("mojolearn " + version)
    print("library " + library.path)
    print("schema hash " + String(schema))
    return 0


def _run_command(command: CliCommand, request: CliRequest) raises -> Int:
    var place = cli_find(command.host_only)
    if place.path.byte_length() == 0:
        return _no_library(place, request.json)
    if place.note.byte_length() > 0:
        print(place.note, file=stderr)
    var library = CliLibrary(place.path)
    library.check_schema()
    var answer: CliAnswer
    if command.action == CLI_ACTION_FUNCTION:
        answer = library.call(command.target, request)
    elif command.action == CLI_ACTION_COVERAGE:
        answer = library.coverage()
    elif command.action == CLI_ACTION_ESTIMATOR:
        var pair = cli_pieces(command.target, ".")
        answer = library.run_estimator(pair[0], pair[1], request)
    else:
        raise Error("RuntimeError: mojolearn: the command table has an action of no kind: " + command.action)
    if answer.refused:
        # (a question answered in text, the catalog's, refuses its words: 2, as `python -m mojolearn` gives)
        var asked = command.action == CLI_ACTION_FUNCTION and command.form == "text"
        return _refused(2 if asked else 1, answer.refusal, answer.detail, request.json)
    var status = 0
    if answer.result != 0:
        var notices = library.notices(answer.result)
        for k in range(len(notices)):  # small-loop(the warnings of one call)
            print("warning: " + notices[k], file=stderr)
    if command.action == CLI_ACTION_COVERAGE:
        _print_coverage(library, answer.result, command.target, request.json)
    elif command.field.byte_length() > 0:
        if command.form == "json":
            status = _print_document(library.bytes(answer.result, command.field))
        else:
            _print_text(library.text(answer.result, command.field))
    if status == 0 and command.say.byte_length() > 0:
        print(_filled(command.say, library, answer.result, request))
    library.free(answer.result)
    return status


def _run(args: List[String]) raises -> Int:
    var commands = cli_table(cli_rows())
    if len(args) == 0:
        print(cli_help(commands), file=stderr)
        return 2
    if args[0] == "--help" or args[0] == "-h":
        print(cli_help(commands))
        return 0
    if args[0] == "--version":
        var json = len(args) > 1 and args[1] == "--json"
        var known = 2 if json else 1
        if len(args) > known:
            var message = "unrecognized arguments: " + args[known]
            return _refused(2, "mojolearn --version: error: " + message,
                            cli_refusal_json(String("INVALID_ARGUMENT"), message), json)
        return _version(json)
    var request = cli_request(commands, args)
    if request.status == CLI_HELP:
        print(cli_command_help(commands, request.words))
        return 0
    if request.status == CLI_REFUSED:
        var message = "mojolearn: " + request.message
        if request.command >= 0:
            message = "mojolearn " + request.words + ": error: " + request.message + "\n" + "usage: mojolearn " + request.words + " --help"
        else:
            message += "\nusage: mojolearn --help"
        return _refused(2, message, cli_refusal_json(String("INVALID_ARGUMENT"), request.message), request.json)
    return _run_command(commands[request.command], request)


def cli_run(args: List[String]) -> Int:
    """Run the command line `args` (the words after the program's name); the process's exit status."""
    try:
        return _run(args)
    except problem:
        var json = False
        for i in range(len(args)):  # small-loop(the words of one command line)
            json = json or args[i] == "--json"
        var message = String(problem)
        # (cli/cli_library.mojo's own refusals of a file that is no library this program can use begin with ImportError)
        var identifier = String("LIBRARY_NOT_FOUND") if message.startswith("ImportError: ") else String("INTERNAL")
        return _refused(1, message, cli_refusal_json(identifier, message), json)
