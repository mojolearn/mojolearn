# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE USER TYPED, READ AGAINST THE COMMAND TABLE (cli/cli_table.mojo): which command, and the named values its
function gets. The rules are `python -m mojolearn`'s: a selector flag picks the form of a command and gives its first
positional values; `--flag value` and `--flag=value`; a switch takes no value, and a yes-or-no option is `--name` or
`--no-name`; an option given twice keeps the last; `--` ends the options. A word that begins with a dash is an option
unless it is a number or holds a space (`_is_option`); a value that looks like one is given as `--flag=value` or after
`--`. Whether a value is a good one is the core's to say: only a whole number that is none is refused here, because it
cannot be sent as one.

Two flags belong to every command: `--help` (`-h`), and `--json`, which is the command's own option when it has one and
otherwise only asks for a refusal as a JSON object.

Pure: no state, no library, nothing printed. Serial: a handful of words, once per run."""
from cli.cli_table import (
    CliCommand, CliParam, cli_whole_number, CLI_ACTION_PYTHON, CLI_PLACE_OPTION, CLI_PLACE_REQUIRED,
)
from cli.commands_generated import CLI_VALUE_INT, CLI_VALUE_BOOL, CLI_VALUE_TEXT

comptime CLI_RUN = 0
comptime CLI_HELP = 1
comptime CLI_REFUSED = 2
#: the exit status for a GPU library that is still packed in its wheel (python_capi/mojolearn_diagnostics.py PACKED_STATUS)
comptime CLI_PACKED_STATUS = 78
comptime _JSON_FLAG = "--json"


struct CliRequest(Movable):
    """The reading of one command line. `status` CLI_RUN: `command` (an index of the table) runs with the values
    `names[k]` = `kinds[k]`, `integers[k]`, `texts[k]`; CLI_HELP: the help of `words`; CLI_REFUSED: `message` says
    why. `json`: `--json` was given."""

    var status: Int
    var words: String
    var command: Int
    var message: String
    var json: Bool
    var names: List[String]
    var kinds: List[Int]
    var integers: List[Int64]
    var texts: List[String]

    def __init__(out self):
        self.status = CLI_RUN
        self.words = String("")
        self.command = -1
        self.message = String("")
        self.json = False
        self.names = List[String]()
        self.kinds = List[Int]()
        self.integers = List[Int64]()
        self.texts = List[String]()

    def refuse(mut self, var message: String):
        """The first refusal stands."""
        if self.status != CLI_REFUSED:
            self.status = CLI_REFUSED
            self.message = message^

    def at(self, name: String) -> Int:
        """The index of value `name`, -1 when it was not given."""
        for k in range(len(self.names)):  # small-loop(the values of one command)
            if self.names[k] == name:
                return k
        return -1

    def put(mut self, name: String, kind: Int, integer: Int, text: String):
        """Set value `name`; one given before is replaced."""
        var k = self.at(name)
        if k >= 0:
            self.kinds[k] = kind
            self.integers[k] = Int64(integer)
            self.texts[k] = text.copy()
            return
        self.names.append(name.copy())
        self.kinds.append(kind)
        self.integers.append(Int64(integer))
        self.texts.append(text.copy())

    def put_text(mut self, param: CliParam, which: Int, text: String):
        """The text the user gave for name `which` of `param`, as its kind; a whole number that is none is refused."""
        if param.kind != "int":
            self.put(param.names[which], CLI_VALUE_TEXT, 0, text)
            return
        var value = 0
        if cli_whole_number(text, value):
            self.put(param.names[which], CLI_VALUE_INT, value, String(""))
        else:
            var shown = param.flag.copy() if param.place == CLI_PLACE_OPTION else param.names[which].copy()
            self.refuse("argument " + shown + ": invalid int value: '" + text + "'")


def _holds(args: List[String], word: String) -> Int:
    """The place of the option `word` in `args`, -1 when it is not there: what follows `--` is values, never an option."""
    for i in range(len(args)):  # small-loop(the words of one command line)
        if args[i] == word:
            return i
        if args[i] == "--":
            return -1
    return -1


def _is_option(word: String) -> Bool:
    """Whether `word` is written as an option (or is `--`): it begins with a dash and is more than the dash, is no number
    (-5, -.5) and no text with a space before any `=`."""
    var view = word.as_bytes()
    if len(view) < 2 or Int(view[0]) != 45:
        return False
    var second = Int(view[1])
    if second == 46 or (second >= 48 and second <= 57):
        return False
    var space = word.find(" ")
    var equals = word.find("=")
    return space < 0 or (equals >= 0 and equals < space)


def _known(commands: List[CliCommand], words: String) -> Bool:
    for i in range(len(commands)):  # small-loop(the table)
        if commands[i].words == words:
            return True
    return False


def _pick(commands: List[CliCommand], words: String, args: List[String]) -> Int:
    """The first form of command `words` whose selector is in `args`, else its default form; -1 when it has none."""
    var plain = -1
    for i in range(len(commands)):  # small-loop(the table)
        if commands[i].words != words:
            continue
        if commands[i].selector.byte_length() == 0:
            if plain < 0:
                plain = i
        elif _holds(args, commands[i].selector) >= 0:
            return i
    return plain


def _ordered(command: CliCommand, args: List[String]) -> List[String]:
    """`args` with the selector taken out and the values after it put first (they are the first positional ones)."""
    if command.selector.byte_length() == 0:
        return args.copy()
    var at = _holds(args, command.selector)
    var end = min(at + 1 + command.nargs, len(args))
    var ordered = List[String]()
    for i in range(at + 1, end):  # small-loop(the selector's values)
        ordered.append(args[i].copy())
    for i in range(len(args)):  # small-loop(the words of one command line)
        if i < at or i >= end:
            ordered.append(args[i].copy())
    return ordered^


def _negative(param: CliParam) -> String:
    """The flag that says no to a yes-or-no option: --no-name for --name."""
    return "--no-" + String(param.flag[byte = 2 : param.flag.byte_length()])


def _option(command: CliCommand, flag: String) -> Int:
    for k in range(len(command.params)):  # small-loop(the options of one command)
        ref param = command.params[k]
        if param.place == CLI_PLACE_OPTION and (param.flag == flag or (param.kind == "yesno" and _negative(param) == flag)):
            return k
    return -1


def _read_values(command: CliCommand, args: List[String], mut request: CliRequest):
    """The options and positional values of `args` into `request`."""
    var loose = List[String]()
    var ended = False
    var i = 0
    while i < len(args) and request.status == CLI_RUN:  # small-loop(the words of one command line)
        var word = args[i].copy()
        i += 1
        if ended or not _is_option(word):
            loose.append(word^)
            continue
        if word == "--":
            ended = True
            continue
        var equals = word.find("=")
        var flag = String(word[byte=0:equals]) if equals >= 0 else word.copy()
        var which = _option(command, flag)
        if which < 0:
            if flag != _JSON_FLAG or equals >= 0:
                request.refuse("unrecognized arguments: " + word)
            continue
        ref param = command.params[which]
        if param.kind == "bool" or param.kind == "yesno":
            if equals >= 0:
                request.refuse("argument " + flag + ": it takes no value")
            else:
                request.put(param.names[0], CLI_VALUE_BOOL, 1 if flag == param.flag else 0, String(""))
            continue
        var wanted = len(param.names)
        if equals >= 0:
            if wanted != 1:
                request.refuse("argument " + flag + ": expected " + String(wanted) + " arguments")
            else:
                request.put_text(param, 0, String(word[byte = equals + 1 : word.byte_length()]))
            continue
        for k in range(wanted):  # small-loop(one value, or a pair)
            if i >= len(args) or _is_option(args[i]):
                request.refuse("argument " + flag + ": expected " + (String("one argument") if wanted == 1 else String(wanted)
                    + " arguments"))
                break
            request.put_text(param, k, args[i])
            i += 1
    if request.status != CLI_RUN:
        return
    var taken = 0
    var missing = String("")
    for k in range(len(command.params)):  # small-loop(the positional values of one command, in their order)
        ref param = command.params[k]
        if param.place == CLI_PLACE_OPTION:
            continue
        if taken < len(loose):
            request.put_text(param, 0, loose[taken])
            taken += 1
        elif param.place == CLI_PLACE_REQUIRED:
            missing += (String("") if missing.byte_length() == 0 else String(", ")) + param.names[0]
    if missing.byte_length() > 0:
        request.refuse("the following arguments are required: " + missing)
    elif taken < len(loose):
        request.refuse("unrecognized arguments: " + loose[taken])
    for k in range(len(command.params)):  # small-loop(the options of one command)
        ref param = command.params[k]
        if param.fallback.byte_length() > 0 and request.at(param.names[0]) < 0:
            request.put_text(param, 0, param.fallback)


def cli_request(commands: List[CliCommand], args: List[String]) -> CliRequest:
    """The reading of `args` (the words after the program's name; at least one)."""
    var request = CliRequest()
    request.json = _holds(args, _JSON_FLAG) >= 0
    var used = 1
    request.words = args[0].copy()
    if len(args) > 1 and _known(commands, args[0] + " " + args[1]):
        used = 2
        request.words = args[0] + " " + args[1]
    elif not _known(commands, request.words):
        request.refuse("unknown command '" + args[0] + "'")
        return request^
    var rest = List[String]()
    for i in range(used, len(args)):  # small-loop(the words of one command line)
        rest.append(args[i].copy())
    if _holds(rest, "--help") >= 0 or _holds(rest, "-h") >= 0:
        request.status = CLI_HELP
        return request^
    request.command = _pick(commands, request.words, rest)
    if request.command < 0:
        request.refuse("'" + request.words + "' needs one of its options (mojolearn " + request.words + " --help)")
        return request^
    if commands[request.command].action == CLI_ACTION_PYTHON:
        request.refuse("'" + request.words + "' is a command of the Python package: run `" + commands[request.command].target + "`")
        return request^
    _read_values(commands[request.command], _ordered(commands[request.command], rest), request)
    return request^


# ---- the help, from the table


def _shown(command: CliCommand) -> String:
    """`command` as its usage line writes it."""
    var line = "mojolearn " + command.words
    if command.selector.byte_length() > 0:
        line += " " + command.selector
    for k in range(len(command.params)):  # small-loop(the options of one command)
        ref param = command.params[k]
        if param.place != CLI_PLACE_OPTION:
            var name = param.names[0].upper()
            line += " " + (name if param.place == CLI_PLACE_REQUIRED else "[" + name + "]")
    return line^


def _param_line(param: CliParam) -> String:
    var line = String("  ")
    if param.place != CLI_PLACE_OPTION:
        line += param.names[0].upper()
    else:
        line += param.flag
        if param.kind == "pair":
            line += " A B"
        elif param.kind == "int":
            line += " N"
        elif param.kind == "yesno":
            line += ", " + _negative(param)
        elif param.kind != "bool":
            line += " " + param.names[0].upper()
    line += "\n      " + param.doc
    if param.fallback.byte_length() > 0:
        line += " Default: " + param.fallback + "."
    return line^


def cli_help(commands: List[CliCommand]) -> String:
    """Every command with one line on what it does."""
    var text = String("usage: mojolearn <command> [arguments] [--options]\n       mojolearn <command> --help\n\ncommands:")
    for i in range(len(commands)):  # small-loop(the table)
        text += "\n  " + _shown(commands[i]) + "\n      " + commands[i].summary
    text += "\n  mojolearn --version\n      The version, the library in use and its schema hash."
    text += "\n\nWith --json a refusal is also printed as a JSON object on standard output."
    text += "\n\nexit status:\n  0   done; for a verification, every result is the recorded one"
    text += "\n  1   the library refused the command, or there is no library to use; for a verification, a result differs"
    text += "\n  2   words this program does not know, or a question the catalog refuses"
    text += "\n  3, 4, 5   a verification only: refused for a fast library; could not run; no reference is recorded"
    text += "\n  " + String(CLI_PACKED_STATUS) + "  the GPU library is still packed in the Python package: `python -m mojolearn_diagnostics unpack`"
    text += "\n      unpacks it; MOJOLEARN_LIB_NAME=mojolearn_core uses the CPU library"
    return text^


def cli_command_help(commands: List[CliCommand], words: String) -> String:
    """The forms of command `words`, each with its options."""
    var text = String("")
    for i in range(len(commands)):  # small-loop(the table)
        ref command = commands[i]
        if command.words != words:
            continue
        text += (String("") if text.byte_length() == 0 else String("\n\n")) + "usage: " + _shown(command)
        if len(command.params) > 0:
            text += " [--options]"
        text += "\n  " + command.summary
        for k in range(len(command.params)):  # small-loop(the options of one command)
            text += "\n" + _param_line(command.params[k])
    return text^
