# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PARAMS TEXT OF A MODEL FILE: a state's construct values as text lines, written by `archive_params_text` /
`archive_params_text_except` and put back by `archive_put_params`. The line forms are in the module note of
core/archive_member_module.mojo (`params`). Its writers: the module file (core/archive_member_module.mojo), the forests
(xtrees/archive_member_trees.mojo), GBDT (gbdt/archive_member_gbdt.mojo), the Gaussian processes
(gaussian_process/archive_member_gp.mojo, member `settings`).

WHY ITS OWN MODULE (lane w723): it was part of core/archive_member_module.mojo, which imports the host door for its
load; a family unit's format body that writes this text compiled the door for it. The functions are the same.

Once per save or load; one pass over a state's few tens of named values. Python-free."""
from std.memory import bitcast
from core.archive_member_common import (
    ArchiveLoad, archive_value_int, archive_value_float, archive_value_bool, archive_value_text, archive_value_whole,
)
from core.member_lent import lent_owned
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_NAMED_ARRAYS,
)

comptime _HEADER = "#mojolearn-module-1 params"


def _named_arrays_param(index: Int, name: String) raises -> Bool:
    """Parameter `name` is read as named arrays (a block's weights: carried by the file's blocks, not its params)."""
    ref e = schema_estimator_ref(index)[]
    for p in range(len(e.params)):  # small-loop(the estimator's parameters, once per save)
        if e.params[p].name == name:
            return e.params[p].reads == SCHEMA_NAMED_ARRAYS
    return False


def _bits(numbers: List[Float64]) -> String:
    var text = String("")
    for j in range(len(numbers)):  # small-loop(a parameter's elements, once per save)
        if j > 0:
            text += ","
        text += String(Int(bitcast[DType.int64](numbers[j])))
    return text^


def _ints(words: List[Int64]) -> String:
    var text = String("")
    for j in range(len(words)):  # small-loop(a parameter's exact elements, once per save)
        if j > 0:
            text += ","
        text += String(Int(words[j]))
    return text^


def _plain(text: String) -> Bool:
    """A text the params line carries (no TAB, no newline)."""
    return text.find("\t") < 0 and text.find("\n") < 0


def archive_params_text(record: MemberSchemaRecord, strict: Bool) raises -> String:
    """The record's construct values as the file's params text (`archive_params_text_except`, nothing else left
    out). Once per save."""
    return archive_params_text_except(record, strict, String(""))


def archive_params_text_except(record: MemberSchemaRecord, strict: Bool, carried: String) raises -> String:
    """The record's construct values as the file's params text (module note). Shared (lane fix-trees-meta, smoke
    2afcec3334: the trees' files held no settings, so a loaded forest or GBDT answered another member digest): the
    tree formats write the same text as their `params` member (xtrees/archive_member_trees.mojo,
    gbdt/archive_member_gbdt.mojo). `strict`: a value of a kind the text does not carry is refused in words (the
    module file); False leaves it out (the tree formats, whose files held no settings before: a save never refused
    for one). A DICT (GBDT's class_weights) is carried as `d`. `carried` ("" none): the one parameter the format
    carries in a member of its own and its load always puts from there (a forest's inference_engine from its tag, a
    GBDT's loss from its `loss` member, a Gaussian process's kernel), left out of the text: (lane roundtrip-trees,
    smoke 17b5d89640: 225 tree lanes refused "the model file saved again from its loaded state differs / holds N
    bytes") written here as well, it came back from the load FIRST (another key order: the second save's text listed it
    first) or, when the fit was made without it, came back at all (one line more); so a loaded state saved again wrote
    another params text. One compare per value, once per save.

    ORDER (lane audit-roundtrip): the lines are written in NAME order (String byte order), never in the record's
    order, which is the history of the construction and set_params calls: two states of the same settings given in
    another order wrote other bytes, and a load (which puts the format's own values first, then the text's) could
    reorder them. One insertion of each line into a name-ordered index, once per save (a few tens of names)."""
    var names = List[String]()
    var lines = List[String]()
    for k in range(len(record.keys)):  # small-loop(the state's named values, once per save)
        var name = record.keys[k].copy()
        if name == "device" or name == "numeric_mode" or name == carried or _named_arrays_param(record.index, name):
            continue
        var v = lent_owned(record.values[k])  # a LENT array read into an owned value (the save writes its words)
        var line = name + "\t"
        if v.kind == SCHEMA_VALUE_INT:
            line += "i\t" + String(Int(v.integer))
        elif v.kind == SCHEMA_VALUE_FLOAT:
            line += "f\t" + String(Int(bitcast[DType.int64](v.number)))
        elif v.kind == SCHEMA_VALUE_BOOL:
            line += "b\t" + (String("1") if (v.integer != 0 or v.number != 0.0) else String("0"))
        elif v.kind == SCHEMA_VALUE_TEXT:
            if not _plain(v.text):
                continue
            line += (String("t\t") if len(v.texts) > 0 else String("s\t")) + v.text
        elif v.kind == SCHEMA_VALUE_NONE:
            line += "n\t" + String(Int(v.integer))
        elif v.kind == SCHEMA_VALUE_NUMBERS:
            line += "q\t" + _bits(v.numbers) + "\t" + _ints(v.exact) + "\t" + String(Int(v.integer))
        elif v.kind == SCHEMA_VALUE_ARRAY:
            line += ("a\t" + String(v.cols) + "\t" + _bits(v.numbers) + "\t" + _ints(v.exact) + "\t"
                + String(Int(v.integer)))
        elif v.kind == SCHEMA_VALUE_DICT:
            # d DICT: the key count, then each text key after a U+001F (0: numeric keys, held in `numbers` as the
            # value says) <TAB> the float64 bits <TAB> the exact ints <TAB> the integer word. The count keeps an empty
            # dict, an empty-string key and a numeric-key dict apart (audit fix-trees-meta: the joined keys alone
            # read one '' key back as a numeric-key dict)
            var joined = String(len(v.keys))
            var plain = True
            for j in range(len(v.keys)):  # small-loop(a dict parameter's keys, once per save)
                joined += chr(0x1F)
                joined += v.keys[j]
                if not _plain(v.keys[j]) or v.keys[j].find(chr(0x1F)) >= 0:
                    plain = False
            if not plain:
                if strict:
                    raise Error("ValueError: mojolearn " + record.name + ".save: parameter " + name + " holds a "
                        + "dict key the file does not carry")
                continue
            line += ("d\t" + joined + "\t" + _bits(v.numbers) + "\t" + _ints(v.exact) + "\t"
                + String(Int(v.integer)))
        else:
            if not strict:
                continue  # a tree format's file: a value of another kind is left out (docstring)
            raise Error("ValueError: mojolearn " + record.name + ".save: parameter " + name + " holds a value the "
                + "module file does not carry")
        names.append(name^)
        lines.append(line^)
    var order = List[Int]()
    for i in range(len(names)):  # small-loop(the written values, once per save)
        var at = len(order)
        order.append(i)
        while at > 0 and names[i] < names[order[at - 1]]:  # small-loop(one insertion)
            order[at] = order[at - 1]
            at -= 1
        order[at] = i
    var text = String(_HEADER) + "\n"
    for j in range(len(order)):  # small-loop(the written values, in name order)
        text += lines[order[j]] + "\n"
    return text^


def _f64_list(text: String) raises -> List[Float64]:
    var values = List[Float64]()
    if text.byte_length() == 0:
        return values^
    var parts = text.split(",")
    for j in range(len(parts)):  # small-loop(a parameter's elements, once per load)
        values.append(bitcast[DType.float64](Int64(atol(String(parts[j])))))
    return values^


def _i64_list(text: String) raises -> List[Int64]:
    var values = List[Int64]()
    if text.byte_length() == 0:
        return values^
    var parts = text.split(",")
    for j in range(len(parts)):  # small-loop(a parameter's exact elements, once per load)
        values.append(Int64(atol(String(parts[j]))))
    return values^


def _bad_params(line: String) -> Error:
    return Error("ValueError: mojolearn: the model bytes hold a params line '" + line + "' that "
        + "mojolearn-module-1 does not write")


def archive_put_params(mut load: ArchiveLoad, text: String) raises:
    """The params text's values put back as the construction's named values (module note). Shared with the tree
    formats (`archive_params_text`): a name the format's own load already put (a forest's inference_engine from its
    tag, a GBDT's loss from its `loss` member; a save of this layout leaves it out of the text,
    `archive_params_text_except`) keeps that value and is not put twice. Once per load."""
    var lines = text.split("\n")
    for i in range(len(lines)):  # small-loop(the saved parameters, once per load)
        var line = String(lines[i])
        if line.byte_length() == 0 or line.startswith("#"):
            continue
        var f = line.split("\t")
        if len(f) < 3:
            raise _bad_params(line)
        var name = String(f[0])
        var kind = String(f[1])
        var value = String(f[2])
        var already = False
        for k in range(len(load.keys)):  # small-loop(the values the format's load put: a few)
            if load.keys[k] == name:
                already = True
                break
        if already:
            continue
        if kind == "i":
            load.put(name, archive_value_int(atol(value)))
        elif kind == "f":
            load.put(name, archive_value_float(bitcast[DType.float64](Int64(atol(value)))))
        elif kind == "b":
            load.put(name, archive_value_bool(value == "1"))
        elif kind == "s":
            load.put(name, archive_value_text(value))
        elif kind == "t":
            var texts = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, value.copy())
            var items = value.split(chr(0x1F))
            for j in range(len(items)):  # small-loop(the TEXTS items)
                texts.texts.append(String(items[j]))
            load.put(name, texts^)
        elif kind == "n":
            load.put(name, SchemaValue(SCHEMA_VALUE_NONE, 0.0, Int64(atol(value)), String("")))
        elif kind == "q":
            if len(f) < 5:
                raise _bad_params(line)
            var numbers = SchemaValue(_f64_list(value))
            numbers.exact = _i64_list(String(f[3]))
            numbers.integer = Int64(atol(String(f[4])))
            load.put(name, numbers^)
        elif kind == "a":
            if len(f) < 6:
                raise _bad_params(line)
            var array = SchemaValue(SCHEMA_VALUE_ARRAY, _f64_list(String(f[3])), Int(atol(value)), List[String]())
            array.exact = _i64_list(String(f[4]))
            array.integer = Int64(atol(String(f[5])))
            archive_value_whole(array)
            load.put(name, array^)
        elif kind == "d":
            if len(f) < 6:
                raise _bad_params(line)
            var keys = List[String]()
            var items = value.split(chr(0x1F))
            if len(items) < 1 or atol(String(items[0])) != len(items) - 1:
                raise _bad_params(line)  # the key count disagrees with the keys (a file this writer did not make)
            for j in range(1, len(items)):  # small-loop(the dict's keys)
                keys.append(String(items[j]))
            var mapping = SchemaValue(SCHEMA_VALUE_DICT, _f64_list(String(f[3])), 0, keys^)
            mapping.exact = _i64_list(String(f[4]))
            mapping.integer = Int64(atol(String(f[5])))
            archive_value_whole(mapping)
            load.put(name, mapping^)
        else:
            raise _bad_params(line)
