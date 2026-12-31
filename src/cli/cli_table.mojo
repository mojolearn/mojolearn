# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COMMAND TABLE OF THE NATIVE COMMAND LINE, read from its generated rows (cli/commands_generated.mojo, written by
tools/ops/adapter_templates/cli_template.py, whose note states each column). A command is a row there and nothing
here: no module of src/cli/ names one.

  C  words  selector  nargs  action  target  form  field  host  say  summary      one command (or one form of it)
  P  name  kind  place  flag  fallback  doc                                       one option of the C row above

Read once per run of the program: a few dozen commands, about a hundred and fifty rows; serial, there is nothing to
split."""

#: a C row's action
comptime CLI_ACTION_FUNCTION = "function"
comptime CLI_ACTION_COVERAGE = "coverage"
comptime CLI_ACTION_ESTIMATOR = "estimator"
comptime CLI_ACTION_PYTHON = "python"  # a command of the Python package only: `target` is the line that runs it
#: a P row's place
comptime CLI_PLACE_OPTION = 0
comptime CLI_PLACE_REQUIRED = 1
comptime CLI_PLACE_OPTIONAL = 2
comptime _COMMAND_CELLS = 11
comptime _PARAM_CELLS = 7


def cli_pieces(text: String, mark: String) -> List[String]:
    """`text` cut at every `mark`, the empty pieces kept."""
    var pieces = List[String]()
    for piece in text.split(mark):  # small-loop(the cells of one row)
        pieces.append(String(piece))
    return pieces^


def cli_whole_number(text: String, mut value: Int) -> Bool:
    """`text` as a whole number (digits, an optional sign) into `value`; False, `value` unchanged, for anything else or
    a number an int64 cannot hold."""
    var view = text.as_bytes()
    var n = len(view)
    var i = 0
    var negative = False
    if n > 0 and (Int(view[0]) == 45 or Int(view[0]) == 43):
        negative = Int(view[0]) == 45
        i = 1
    if i == n:
        return False
    var total = 0
    while i < n:  # small-loop(the digits of one number)
        var digit = Int(view[i]) - 48
        if digit < 0 or digit > 9 or total > (9223372036854775807 - digit) // 10:
            return False
        total = total * 10 + digit
        i += 1
    value = -total if negative else total
    return True


def _cell_number(text: String) raises -> Int:
    var value = 0
    if not cli_whole_number(text, value):
        raise Error("RuntimeError: mojolearn: the command table holds '" + text + "' where a number belongs")
    return value


struct CliParam(Copyable, Movable):
    """One option or positional value of a command. `names`: the function's parameter (two for a pair, one flag with
    two values)."""

    var names: List[String]
    var kind: String
    var place: Int
    var flag: String
    var fallback: String
    var doc: String

    def __init__(out self, cells: List[String]) raises:
        if len(cells) != _PARAM_CELLS:
            raise Error("RuntimeError: mojolearn: an option row of the command table has " + String(len(cells))
                + " cells, not " + String(_PARAM_CELLS))
        self.names = cli_pieces(cells[1], ",")
        self.kind = cells[2].copy()
        self.place = _cell_number(cells[3])
        self.flag = cells[4].copy()
        self.fallback = cells[5].copy()
        self.doc = cells[6].copy()


struct CliCommand(Copyable, Movable):
    """One command: what the user types (`words`, and `selector` for a form of it a flag picks), what it runs
    (`action`, `target`), how its answer is read (`form`, `field`) and its options."""

    var words: String
    var selector: String
    var nargs: Int
    var action: String
    var target: String
    var form: String
    var field: String
    var host_only: Bool
    var say: String
    var summary: String
    var params: List[CliParam]

    def __init__(out self, cells: List[String]) raises:
        if len(cells) != _COMMAND_CELLS:
            raise Error("RuntimeError: mojolearn: a command row of the command table has " + String(len(cells))
                + " cells, not " + String(_COMMAND_CELLS))
        self.words = cells[1].copy()
        self.selector = cells[2].copy()
        self.nargs = _cell_number(cells[3])
        self.action = cells[4].copy()
        self.target = cells[5].copy()
        self.form = cells[6].copy()
        self.field = cells[7].copy()
        self.host_only = cells[8] == "1"
        self.say = cells[9].copy()
        self.summary = cells[10].copy()
        self.params = List[CliParam]()


def cli_table(rows: List[String]) raises -> List[CliCommand]:
    """The commands of `rows` in their order, each with its options."""
    var commands = List[CliCommand]()
    for i in range(len(rows)):  # small-loop(the table's rows, once per run)
        var cells = cli_pieces(rows[i], "\t")
        if cells[0] == "C":
            commands.append(CliCommand(cells))
        elif cells[0] == "P" and len(commands) > 0:
            commands[len(commands) - 1].params.append(CliParam(cells))
        else:
            raise Error("RuntimeError: mojolearn: the command table has a row of no kind: " + rows[i])
    return commands^
