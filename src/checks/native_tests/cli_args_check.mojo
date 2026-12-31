# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NATIVE COMMAND LINE READS ITS WORDS (cli/cli_table.mojo, cli/cli_args.mojo) over a table of a few commands written
here, not the generated one: which form of a command a flag picks, where each value goes, what is refused. Every
expectation is worked out by hand from the rows below. No library is opened (tools/ops/cli_check.py runs the built
program over a real one). Light and serial: a few short lists."""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from cli.cli_args import cli_request, cli_command_help, CliRequest, CLI_RUN, CLI_HELP, CLI_REFUSED
from cli.cli_table import cli_table, cli_whole_number, CliCommand
from cli.commands_generated import CLI_VALUE_INT, CLI_VALUE_BOOL, CLI_VALUE_TEXT


def _commands() raises -> List[CliCommand]:
    var rows: List[String] = [
        "C\tcheck\t--pair\t2\tfunction\tm.pair\tjson\tvalue\t0\t\tCompare two.",
        "P\ta\tstr\t1\t\t\tThe first.",
        "P\tb\tstr\t1\t\t\tThe second.",
        "P\tas_json\tbool\t0\t--json\t\tAs JSON.",
        "C\tcheck\t\t0\tfunction\tm.all\tjson\tvalue\t0\tsaid\tRun all.",
        "P\trepeats\tint\t0\t--repeats\t\tRuns.",
        "P\tfrom_a,from_b\tpair\t0\t--from\t\tTwo files.",
        "P\tlanes\tstr\t2\t\t\tLanes.",
        "C\tset port\t\t0\testimator\tC.run\ttext\t\t0\t\tServe.",
        "P\tport\tint\t0\t--port\t7777\tThe port.",
        "P\twide\tyesno\t0\t--wide\t\tWide or not.",
        "C\tpick\t--only\t0\tcoverage\tname=text\ttext\t\t1\t\tList.",
        "C\telsewhere\t\t0\tpython\tpython -m a_module elsewhere\ttext\t\t0\t\tIn Python.",
    ]
    return cli_table(rows)


def _read(line: String) raises -> CliRequest:
    var words = List[String]()
    for word in line.split(" "):  # small-loop(the words of one test line)
        words.append(String(word))
    return cli_request(_commands(), words)


def _text(request: CliRequest, name: String) raises -> String:
    var k = request.at(name)
    require(k >= 0 and request.kinds[k] == CLI_VALUE_TEXT, "no text value " + name)
    return request.texts[k].copy()


def _whole(request: CliRequest, name: String) raises -> Int:
    var k = request.at(name)
    require(k >= 0 and request.kinds[k] == CLI_VALUE_INT, "no whole number " + name)
    return Int(request.integers[k])


def _refused(line: String, words: String) raises:
    var request = _read(line)
    require(request.status == CLI_REFUSED, "'" + line + "' was not refused")
    require(request.message.find(words) >= 0, "'" + line + "' was refused with: " + request.message)


def test_a_selector_picks_the_form_and_gives_its_first_values() raises:
    var request = _read("check --json --pair x y")
    require(request.status == CLI_RUN and request.command == 0, "the form --pair picks")
    require(_text(request, "a") == "x" and _text(request, "b") == "y", "the selector's values are a and b")
    var k = request.at("as_json")
    require(k >= 0 and request.kinds[k] == CLI_VALUE_BOOL and request.integers[k] == Int64(1), "the switch is true")
    require(request.json and len(request.names) == 3, "three values and no more")


def test_the_default_form_takes_options_in_both_spellings() raises:
    var request = _read("check --repeats 2 --repeats=-3 --from p q K,L")
    require(request.status == CLI_RUN and request.command == 1, "the default form")
    require(_whole(request, "repeats") == -3, "the last one given is kept")
    require(_text(request, "from_a") == "p" and _text(request, "from_b") == "q", "one flag, two values")
    require(_text(request, "lanes") == "K,L", "the positional value")
    require(_read("check").at("lanes") < 0, "a positional that may be left out is not sent")


def test_two_words_a_default_and_the_words_after_two_dashes() raises:
    require(_whole(_read("set port"), "port") == 7777, "the table's own default")
    require(_whole(_read("set port --port 1"), "port") == 1, "a given value over the default")
    require(_text(_read("check -- --repeats"), "lanes") == "--repeats", "after -- a word is a value")


def test_after_two_dashes_no_word_is_an_option() raises:
    var request = _read("check -- --help")
    require(request.status == CLI_RUN and _text(request, "lanes") == "--help", "--help after -- is a value")
    require(not _read("check -- --json").json, "--json after -- asks for nothing")
    # (--pair after -- does not pick the form --pair: the default form gets it as its one positional value)
    request = _read("check -- --pair")
    require(request.command == 1 and _text(request, "lanes") == "--pair", "a selector after -- picks nothing")


def test_a_number_below_zero_and_a_text_are_values() raises:
    require(_whole(_read("check --repeats -3"), "repeats") == -3, "a number after its flag")
    require(_text(_read("check -5"), "lanes") == "-5" and _text(_read("check -.5"), "lanes") == "-.5", "a number by itself")
    require(_text(_read("check -"), "lanes") == "-", "a lone dash")
    var spaced: List[String] = ["check", "- a note", "--from", "two words", "--x y"]
    var request = cli_request(_commands(), spaced)
    require(request.status == CLI_RUN and _text(request, "lanes") == "- a note", "a text with spaces: " + request.message)
    require(_text(request, "from_a") == "two words" and _text(request, "from_b") == "--x y", "both values of the flag")


def test_text_is_kept_byte_for_byte() raises:
    var words: List[String] = ["set", "port", "--port=8"]
    require(_whole(cli_request(_commands(), words), "port") == 8, "the value after =")
    var named: List[String] = ["check", "--pair", "é=木", ""]
    var request = cli_request(_commands(), named)
    require(_text(request, "a") == "é=木" and _text(request, "b") == "", "UTF-8, an = inside a value, an empty value")


def test_a_command_of_the_python_package_is_said_to_be_one() raises:
    _refused("elsewhere", "'elsewhere' is a command of the Python package: run `python -m a_module elsewhere`")
    _refused("elsewhere --output x", "run `python -m a_module elsewhere`")
    require(_read("elsewhere --help").status == CLI_HELP, "its help is the table's")


def test_a_yes_or_no_option_is_true_false_or_not_given() raises:
    var yes = _read("set port --wide")
    var no = _read("set port --no-wide")
    require(yes.at("wide") >= 0 and yes.integers[yes.at("wide")] == Int64(1), "--wide is true")
    require(no.at("wide") >= 0 and no.integers[no.at("wide")] == Int64(0), "--no-wide is false")
    require(no.kinds[no.at("wide")] == CLI_VALUE_BOOL and _read("set port").at("wide") < 0, "a bool, or not sent")


def test_json_belongs_to_every_command() raises:
    var request = _read("set port --json")
    require(request.status == CLI_RUN and request.json and request.at("json") < 0, "asked, and not sent to the function")


def test_what_is_refused() raises:
    _refused("nothing", "unknown command 'nothing'")
    _refused("set", "unknown command 'set'")
    _refused("check --pair x", "the following arguments are required: b")
    _refused("check --repeats two", "argument --repeats: invalid int value: 'two'")
    _refused("check --repeats", "argument --repeats: expected one argument")
    _refused("check --from p", "argument --from: expected 2 arguments")
    _refused("check --lines", "unrecognized arguments: --lines")
    _refused("check -j", "unrecognized arguments: -j")
    _refused("check --repeats -j", "argument --repeats: expected one argument")
    _refused("check --repeats --", "argument --repeats: expected one argument")
    _refused("check K L", "unrecognized arguments: L")
    _refused("check --pair x y --json=1", "it takes no value")
    _refused("pick", "needs one of its options")


def test_help_is_asked_before_anything_is_read() raises:
    var request = _read("check --repeats two --help")
    require(request.status == CLI_HELP and request.words == "check", "the help of check")
    var text = cli_command_help(_commands(), "check")
    require(text.find("mojolearn check --pair A B") >= 0 and text.find("mojolearn check [LANES]") >= 0, "both forms: " + text)
    require(text.find("--from A B") >= 0 and text.find("--repeats N") >= 0, "the options: " + text)


def test_whole_numbers() raises:
    var value = 5
    require(cli_whole_number("9223372036854775807", value) and value == 9223372036854775807, "the largest int64")
    require(not cli_whole_number("9223372036854775808", value) and value == 9223372036854775807, "one more is refused")
    require(not cli_whole_number("", value) and not cli_whole_number("-", value) and not cli_whole_number("1.0", value),
            "not whole numbers")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
