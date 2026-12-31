# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE LIBRARY AS THE NATIVE COMMAND LINE REACHES IT: found and opened at run time, then called through the C
functions every adapter calls (src/capi/mojolearn_core.h). The program links no core library, so one program serves
every library of its directory.

WHERE THE LIBRARY IS (`cli_find`), the first that holds:
  1. MOJOLEARN_LIB_DIR, when set: that directory and no other, as in every language's package;
  2. the directory of this program (every package keeps it in lib/, beside the libraries), or lib/ beside its directory;
  3. the platform's loader path (LD_LIBRARY_PATH, DYLD_LIBRARY_PATH, the system's directories): the directory the CPU
     library was found in;
  4. MOJOLEARN_LIB: a core library's file, or its directory.
WHICH LIBRARY OF THE DIRECTORY: the choice every adapter makes, by the program that makes it (libmojolearn_select,
adapters/select/): MOJOLEARN_LIB_NAME, else the `identical` library of the GPU present, else the CPU library. A command
that runs on the CPU only (search, describe: the table's `host`) takes the CPU library without looking for a GPU.
A GPU library still packed in its wheel's archive (columns.json "packed") is said to be so, never replaced by the CPU's.

THE LIBRARIES STAY LOADED until the process ends (RTLD_NODELETE): the core keeps process-wide state.

UNSAFE: addresses of this program's own lists passed to the C functions for the length of one call, each list named
again after it; dladdr's answer read once. Once per run; nothing here is in a loop over data."""
from std.ffi import OwnedDLHandle, c_int, external_call
from std.os import getenv
from std.os.path import isdir, isfile, realpath
from std.sys.info import CompilationTarget
from core.host_file_read import host_file_bytes
from core.native_json_value import (
    JsonDoc, json_parse, json_member, json_count, json_item, json_string_is, json_write, json_put,
    json_push, json_add_object, json_add_array, json_add_string, json_add_int, json_add_float,
)
from core.native_string import library_last_error, unsafe_string_from_utf8_cstr
from cli.cli_args import CliRequest
from cli.commands_generated import (
    CLI_ABI_VERSION, CLI_SCHEMA_HASH, CLI_DTYPE_F64, CLI_DTYPE_I64, CLI_DTYPE_U8, CLI_DTYPE_TEXT, CLI_NOTICED,
)

comptime _BytesPtr = MutPointer[UInt8, MutUntrackedOrigin]
comptime _CPU_LIBRARY = "mojolearn_core"


def _suffix() -> String:
    comptime if CompilationTarget.is_macos():
        return String(".dylib")
    else:
        return String(".so")


def _open(path: String) raises -> OwnedDLHandle:
    """dlopen: RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE. Refused in words with the loader's reason."""
    var flags = 2 | 4096
    comptime if CompilationTarget.is_macos():
        flags = 2 | 4 | 128
    try:
        return OwnedDLHandle(path, flags=flags)
    except problem:
        raise Error("ImportError: mojolearn: " + path + " could not be opened: " + String(problem))


def _c_text(text: String) -> List[UInt8]:
    """`text`'s bytes and a NUL."""
    var bytes = List[UInt8](capacity=text.byte_length() + 1)
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(the bytes of one name or value)
        bytes.append(view[i])
    bytes.append(UInt8(0))
    return bytes^


def _directory_of(path: String) -> String:
    var slash = path.rfind("/")
    return String(path[byte=0:slash]) if slash >= 0 else String(".")


def _program_directory() -> String:
    """The directory of this program's file with every link followed; "" when the system does not say."""
    try:
        comptime if CompilationTarget.is_macos():
            var room = List[UInt32](length=1, fill=UInt32(4096))
            var buf = List[UInt8](length=4097, fill=UInt8(0))
            var rc = external_call["_NSGetExecutablePath", c_int](buf.unsafe_ptr(), room.unsafe_ptr())
            var path = unsafe_string_from_utf8_cstr(buf.unsafe_ptr())
            _ = len(buf)
            _ = len(room)
            if rc != 0:
                return String("")
            return _directory_of(realpath(path))
        else:
            return _directory_of(realpath(String("/proc/self/exe")))
    except:
        return String("")


def _loader_directory() -> String:
    """The directory the platform's loader finds the CPU library in; "" when it finds none."""
    try:
        var library = _open("lib" + String(_CPU_LIBRARY) + _suffix())
        var found = library.get_symbol[UInt8]("mojolearn_core_abi_version")
        if not found:
            return String("")
        var info = Array[Int, 4](uninitialized=True)  # Dl_info: dli_fname, dli_fbase, dli_sname, dli_saddr
        if external_call["dladdr", c_int](_BytesPtr(unsafe_from_address=Int(found.value())), info.unsafe_ptr()) == 0:
            return String("")
        var name = _BytesPtr(unsafe_from_address=info[0])
        return _directory_of(realpath(unsafe_string_from_utf8_cstr(name)))
    except:
        return String("")


struct CliPlace(Movable):
    """Where the library is. `path` its file; `note` what the choice has to say (a fall back to the CPU library);
    `refusal` why there is none, `packed` when that is because its archive was not unpacked yet; `searched` the directory
    (or the file MOJOLEARN_LIB names) it was looked for in, "" where nothing named one."""

    var path: String
    var note: String
    var refusal: String
    var searched: String
    var packed: Bool

    def __init__(out self):
        self.path = String("")
        self.note = String("")
        self.refusal = String("")
        self.searched = String("")
        self.packed = False


def _has_core(directory: String) -> Bool:
    return isfile(directory + "/lib" + _CPU_LIBRARY + _suffix()) or isfile(directory + "/columns.json")


def _is_packed(directory: String, name: String) -> Bool:
    """columns.json says library `name` travels in an archive."""
    try:
        var doc = JsonDoc()
        var root = json_parse(doc, host_file_bytes(directory + "/columns.json"))
        var columns = json_member(doc, root, String("columns"))
        for i in range(json_count(doc, columns)):  # small-loop(the package's libraries)
            var column = json_item(doc, columns, i)
            if json_string_is(doc, json_member(doc, column, String("library")), name):
                return json_member(doc, column, String("packed")) >= 0
        return False
    except:
        return False


def _choose(directory: String, host_only: Bool, mut place: CliPlace):
    """The library of `directory` (module note, WHICH LIBRARY) into `place`."""
    var name = getenv("MOJOLEARN_LIB_NAME")
    var cpu_file = directory + "/lib" + _CPU_LIBRARY + _suffix()
    var selector = directory + "/libmojolearn_select" + _suffix()
    if name.byte_length() == 0 and host_only and isfile(cpu_file):
        place.path = cpu_file^
        return
    if isfile(selector):
        try:
            var library = _open(selector)
            var where = _c_text(directory)
            var asked = _c_text(name)
            var buf = List[UInt8](length=4096, fill=UInt8(0))
            var at = Int(buf.unsafe_ptr())
            var rc = library.get_function[Int]("mojolearn_select_library")(Int(where.unsafe_ptr()),
                                                                           Int(asked.unsafe_ptr()), at, len(buf))
            name = unsafe_string_from_utf8_cstr(buf.unsafe_ptr())
            if rc != 0:
                place.refusal = name^
                return
            if library.get_function[Int]("mojolearn_select_note")(at, len(buf)) != 0:
                place.note = unsafe_string_from_utf8_cstr(buf.unsafe_ptr())
            _ = len(where)
            _ = len(asked)
            _ = len(buf)
        except problem:
            place.refusal = "mojolearn: the library choice " + selector + " could not run: " + String(problem)
            return
    elif name.byte_length() == 0:
        name = String(_CPU_LIBRARY)
    var file = directory + "/lib" + name + _suffix()
    if isfile(file):
        place.path = file^
    elif _is_packed(directory, name):
        place.packed = True
        place.refusal = ("mojolearn: the GPU library " + name + " is still packed in the archive this Python package came with, and "
            + "this program does not unpack it. Run `python -m mojolearn_diagnostics unpack` once with that Python, then this "
            + "command again; or set MOJOLEARN_LIB_NAME=" + _CPU_LIBRARY + " to use the CPU library. The native archives of the "
            + "other languages hold it unpacked")
    else:
        place.refusal = "mojolearn: there is no " + file


def cli_find(host_only: Bool) -> CliPlace:
    """The library's file (module note, WHERE)."""
    var place = CliPlace()
    var given = getenv("MOJOLEARN_LIB_DIR")
    if given.byte_length() > 0:
        place.searched = given.copy()
        _choose(given, host_only, place)
        return place^
    var own = _program_directory()
    place.searched = own.copy()
    if own.byte_length() > 0:
        if _has_core(own):
            _choose(own, host_only, place)
            return place^
        var beside = _directory_of(own) + "/lib"
        if _has_core(beside):
            place.searched = beside.copy()
            _choose(beside, host_only, place)
            return place^
    var loaded = _loader_directory()
    if loaded.byte_length() > 0:
        place.searched = loaded.copy()
        _choose(loaded, host_only, place)
        return place^
    var last = getenv("MOJOLEARN_LIB")
    if last.byte_length() > 0:
        place.searched = last.copy()
        if isdir(last):
            _choose(last, host_only, place)
        elif isfile(last):
            place.path = last^
        else:
            place.refusal = "mojolearn: MOJOLEARN_LIB names " + last + ", which is not there"
        return place^
    place.refusal = ("mojolearn: no Mojolearn library was found: not beside this program (" + own + "), nor on the loader's "
        + "path, and neither MOJOLEARN_LIB_DIR (its directory) nor MOJOLEARN_LIB (its file) is set")
    return place^


struct CliValues(Movable):
    """A request's named values as the C functions take them (mojolearn_core.h "NAMED VALUES"): one word per value in
    each list; `store` holds the bytes the addresses point at, for as long as this lives."""

    var n: Int
    var store: List[List[UInt8]]
    var keys: List[Int]
    var kinds: List[Int64]
    var numbers: List[Float64]
    var integers: List[Int64]
    var texts: List[Int]

    def __init__(out self, request: CliRequest):
        self.n = len(request.names)
        self.store = List[List[UInt8]]()
        self.keys = List[Int]()
        self.kinds = List[Int64]()
        self.numbers = List[Float64]()
        self.integers = List[Int64]()
        self.texts = List[Int]()
        for k in range(self.n):  # small-loop(the values of one command)
            var key = _c_text(request.names[k])
            var text = _c_text(request.texts[k])
            # (moving a List moves its pointer, never its elements)
            self.keys.append(Int(key.unsafe_ptr()))
            self.texts.append(Int(text.unsafe_ptr()))
            self.store.append(key^)
            self.store.append(text^)
            self.kinds.append(Int64(request.kinds[k]))
            self.integers.append(request.integers[k])
            self.numbers.append(Float64(Int(request.integers[k])))


struct CliAnswer(Movable):
    """What a call left: `result` its RESULT handle (0 none), or `refusal` the core's words and `detail` the same
    refusal as one JSON object (the core's own fields)."""

    var result: Int
    var refused: Bool
    var refusal: String
    var detail: String

    def __init__(out self):
        self.result = 0
        self.refused = False
        self.refusal = String("")
        self.detail = String("")


def _json_line(doc: JsonDoc, root: Int) raises -> String:
    var bytes = List[UInt8]()
    json_write(doc, root, bytes)
    return String(StringSlice(unsafe_from_utf8=Span(bytes)))


def cli_refusal_json(error: String, message: String) -> String:
    """A refusal of this program itself (no library was asked) as a JSON object: the fields a core's refusal has."""
    return cli_refusal_json(error, message, String(""))


def cli_refusal_json(error: String, message: String, searched: String) -> String:
    """`cli_refusal_json` with where the library was looked for, as "searched" ("": left out)."""
    try:
        var doc = JsonDoc()
        var root = json_add_object(doc)
        var error_node = json_add_string(doc, error)
        var message_node = json_add_string(doc, message)
        json_put(doc, root, String("error"), error_node)
        json_put(doc, root, String("message"), message_node)
        json_put(doc, root, String("reason"), message_node)
        if searched.byte_length() > 0:
            var searched_node = json_add_string(doc, searched)
            json_put(doc, root, String("searched"), searched_node)
        return _json_line(doc, root)
    except:
        return String("{}")


struct CliLibrary(Movable):
    """The opened core library."""

    var handle: OwnedDLHandle
    var path: String

    def __init__(out self, path: String) raises:
        """Opened and checked: a Mojolearn library, of the C interface this program was made for."""
        self.handle = _open(path)
        self.path = path.copy()
        if not self.handle.check_symbol("mojolearn_core_abi_version"):
            raise Error("ImportError: mojolearn: " + path + " is not a Mojolearn library")
        # (called before any other: the core's setup of a process)
        var abi = self.handle.get_function[Int]("mojolearn_core_abi_version")()
        if abi != CLI_ABI_VERSION:
            raise Error("ImportError: mojolearn: " + path + " has C interface version " + String(abi) + ", this program needs "
                + String(CLI_ABI_VERSION) + ": they come from two versions of Mojolearn")

    def schema_hash(self) raises -> Int:
        return self.handle.get_function[Int]("mojolearn_core_schema_hash")()

    def check_schema(self) raises:
        """A library of another description has other functions or options than the command table says."""
        var schema = self.schema_hash()
        if schema != CLI_SCHEMA_HASH:
            raise Error("ImportError: mojolearn: " + self.path + " has schema hash " + String(schema) + ", this program was "
                + "made for " + String(CLI_SCHEMA_HASH) + ": they come from two versions of Mojolearn")

    def version(self) raises -> String:
        var buf = List[UInt8](length=256, fill=UInt8(0))
        var rc = self.handle.get_function[Int]("mojolearn_core_version")(Int(buf.unsafe_ptr()), len(buf), 0)
        var text = unsafe_string_from_utf8_cstr(buf.unsafe_ptr()) if rc == 0 else String("unknown")
        _ = len(buf)
        return text^

    # ---- a RESULT's fields

    def size(self, result: Int, name: String) raises -> List[Int]:
        """[rows, cols, dtype] of field `name` (a TEXT field: cols its bytes)."""
        var key = _c_text(name)
        var words = List[Int](length=3, fill=0)
        var at = Int(words.unsafe_ptr())
        var rc = self.handle.get_function[Int]("mojolearn_result_get")(result, Int(key.unsafe_ptr()), 0, 0, -1, at, at + 8,
                                                                       at + 16)
        _ = len(key)
        if rc != 0:
            raise Error(library_last_error(self.handle))
        return words^

    def _copy(self, result: Int, name: String, at: Int, bytes: Int, dtype: Int) raises:
        var key = _c_text(name)
        var rc = self.handle.get_function[Int]("mojolearn_result_get")(result, Int(key.unsafe_ptr()), at, bytes, dtype, 0, 0,
                                                                       0)
        _ = len(key)
        if rc != 0:
            raise Error(library_last_error(self.handle))

    def bytes(self, result: Int, name: String) raises -> List[UInt8]:
        """A TEXT or uint8 field as stored."""
        var size = self.size(result, name)
        if size[2] != CLI_DTYPE_TEXT and size[2] != CLI_DTYPE_U8:
            raise Error("RuntimeError: mojolearn: the answer's field " + name + " is not text")
        var n = size[1] if size[2] == CLI_DTYPE_TEXT else size[0] * max(size[1], 1)
        n = max(n, 0)
        var out = List[UInt8](length=n, fill=UInt8(0))
        if n > 0:
            self._copy(result, name, Int(out.unsafe_ptr()), n, -1)
        return out^

    def text(self, result: Int, name: String) raises -> String:
        """A field that holds one text, without the NUL that ends it."""
        var bytes = self.bytes(result, name)
        while len(bytes) > 0 and bytes[len(bytes) - 1] == UInt8(0):  # small-loop(the NUL that ends a text)
            _ = bytes.pop()
        return String(StringSlice(unsafe_from_utf8=Span(bytes)))

    def texts(self, result: Int, name: String) raises -> List[String]:
        """A field of several texts: its values, each NUL-ended in the RESULT."""
        var bytes = self.bytes(result, name)
        var values = List[String]()
        var start = 0
        for i in range(len(bytes)):  # small-loop(the bytes of one column of names)
            if bytes[i] == UInt8(0):
                values.append(String(StringSlice(unsafe_from_utf8=Span(bytes)[start:i])))
                start = i + 1
        return values^

    def whole_numbers(self, result: Int, name: String) raises -> List[Int64]:
        var size = self.size(result, name)
        var n = max(size[0] * max(size[1], 1), 0)
        var out = List[Int64](length=n, fill=Int64(0))
        if n > 0:
            self._copy(result, name, Int(out.unsafe_ptr()), n * 8, CLI_DTYPE_I64)
        return out^

    def numbers(self, result: Int, name: String) raises -> List[Float64]:
        var size = self.size(result, name)
        var n = max(size[0] * max(size[1], 1), 0)
        var out = List[Float64](length=n, fill=0.0)
        if n > 0:
            self._copy(result, name, Int(out.unsafe_ptr()), n * 8, CLI_DTYPE_F64)
        return out^

    def notices(self, result: Int) raises -> List[String]:
        """The warnings the call left, in their order (past the end the core answers category -1)."""
        var values = List[String]()
        var more = True
        while more:  # small-loop(the warnings of one call)
            var words = List[Int](length=2, fill=0)  # category, length
            var at = Int(words.unsafe_ptr())
            var rc = self.handle.get_function[Int]("mojolearn_result_notice")(result, len(values), at, 0, 0, at + 8)
            var category = words[0]
            var length = words[1]
            _ = len(words)
            if rc != 0 or category < 0:
                more = False
                continue
            var buf = List[UInt8](length=length + 1, fill=UInt8(0))
            rc = self.handle.get_function[Int]("mojolearn_result_notice")(result, len(values), 0, Int(buf.unsafe_ptr()),
                                                                          len(buf), 0)
            values.append(unsafe_string_from_utf8_cstr(buf.unsafe_ptr()) if rc == 0 else String(""))
            _ = len(buf)
        return values^

    def free(self, result: Int) raises:
        if result != 0:
            _ = self.handle.get_function[Int]("mojolearn_result_free")(result)

    # ---- the calls

    def _names(self, result: Int) raises -> List[String]:
        """The public field names of a RESULT, in its order."""
        var count = List[Int](length=1, fill=0)
        _ = self.handle.get_function[Int]("mojolearn_result_count")(result, Int(count.unsafe_ptr()))
        var n = count[0]
        _ = len(count)
        var names = List[String]()
        for k in range(n):  # small-loop(the fields of one refusal)
            var length = List[Int](length=1, fill=0)
            _ = self.handle.get_function[Int]("mojolearn_result_name")(result, k, 0, 0, Int(length.unsafe_ptr()))
            var buf = List[UInt8](length=length[0] + 1, fill=UInt8(0))
            _ = len(length)
            _ = self.handle.get_function[Int]("mojolearn_result_name")(result, k, Int(buf.unsafe_ptr()), len(buf), 0)
            names.append(unsafe_string_from_utf8_cstr(buf.unsafe_ptr()))
            _ = len(buf)
        return names^

    def _rank(self, result: Int, name: String) raises -> Int:
        var key = _c_text(name)
        var words = List[Int](length=9, fill=0)  # the rank, then eight extents
        var at = Int(words.unsafe_ptr())
        _ = self.handle.get_function[Int]("mojolearn_result_shape")(result, Int(key.unsafe_ptr()), at, at + 8)
        _ = len(key)
        return words[0]

    def _field(self, result: Int, name: String, mut doc: JsonDoc) raises -> Int:
        """Field `name` as a JSON value: a text, a number, or a list of them for a field of rank 1 or more."""
        var nodes = List[Int]()
        var dtype = self.size(result, name)[2]
        if dtype == CLI_DTYPE_TEXT:
            var values = self.texts(result, name)
            for i in range(len(values)):  # small-loop(the values of one refusal field)
                nodes.append(json_add_string(doc, values[i]))
        elif dtype == CLI_DTYPE_F64:
            var values = self.numbers(result, name)
            for i in range(len(values)):  # small-loop(the values of one refusal field)
                nodes.append(json_add_float(doc, values[i]))
        else:
            var values = self.whole_numbers(result, name)
            for i in range(len(values)):  # small-loop(the values of one refusal field)
                nodes.append(json_add_int(doc, Int(values[i])))
        if self._rank(result, name) == 0 and len(nodes) == 1:
            return nodes[0]
        var array = json_add_array(doc)
        for i in range(len(nodes)):  # small-loop(the values of one refusal field)
            json_push(doc, array, nodes[i])
        return array

    def refusal(self) raises -> CliAnswer:
        """The core's last refusal: its words, and its fields as one JSON object (mojolearn_core_last_error_result,
        every public field it gives and none added)."""
        var answer = CliAnswer()
        answer.refused = True
        answer.refusal = library_last_error(self.handle)
        var made = List[Int](length=1, fill=0)
        _ = self.handle.get_function[Int]("mojolearn_core_last_error_result")(Int(made.unsafe_ptr()))
        var result = made[0]
        _ = len(made)
        if result == 0:
            answer.detail = cli_refusal_json(String("INTERNAL"), answer.refusal)
            return answer^
        var doc = JsonDoc()
        var root = json_add_object(doc)
        var names = self._names(result)
        for k in range(len(names)):  # small-loop(the fields of one refusal)
            var node = self._field(result, names[k], doc)
            json_put(doc, root, names[k], node)
        self.free(result)
        answer.detail = _json_line(doc, root)
        return answer^

    def _answer(self, rc: Int, result: Int) raises -> CliAnswer:
        if rc != 0 and rc != CLI_NOTICED:
            self.free(result)
            return self.refusal()
        var answer = CliAnswer()
        answer.result = result
        return answer^

    def call(self, path: String, request: CliRequest) raises -> CliAnswer:
        """The public function at `path` with the request's values, by name; its outputs kept in a RESULT."""
        var name = _c_text(path)
        var made = List[Int](length=1, fill=0)
        var rc = self.handle.get_function[Int]("mojolearn_function_find")(Int(name.unsafe_ptr()), Int(made.unsafe_ptr()))
        _ = len(name)
        if rc != 0:
            return self.refusal()
        var function = made[0]
        made[0] = 0
        var v = CliValues(request)
        rc = self.handle.get_function[Int]("mojolearn_function_call")(
            function, v.n, Int(v.keys.unsafe_ptr()), Int(v.kinds.unsafe_ptr()), Int(v.numbers.unsafe_ptr()),
            Int(v.integers.unsafe_ptr()), Int(v.texts.unsafe_ptr()), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            Int(made.unsafe_ptr()))
        _ = v^  # (read by the call through its addresses)
        return self._answer(rc, made[0])

    def coverage(self) raises -> CliAnswer:
        """mojolearn_verify_coverage's RESULT."""
        var made = List[Int](length=1, fill=0)
        var rc = self.handle.get_function[Int]("mojolearn_verify_coverage")(Int(made.unsafe_ptr()))
        return self._answer(rc, made[0])

    def run_estimator(self, estimator: String, method: String, request: CliRequest) raises -> CliAnswer:
        """`estimator` made with the request's values, its `method` called with nothing, the state freed: the outputs
        in a RESULT."""
        var name = _c_text(estimator)
        var what = _c_text(method)
        var words = List[Int](length=5, fill=0)  # family, state, op, query, result
        var at = Int(words.unsafe_ptr())
        var v = CliValues(request)
        var rc = self.handle.get_function[Int]("mojolearn_estimator_new_named")(
            Int(name.unsafe_ptr()), v.n, Int(v.keys.unsafe_ptr()), Int(v.kinds.unsafe_ptr()), Int(v.numbers.unsafe_ptr()),
            Int(v.integers.unsafe_ptr()), Int(v.texts.unsafe_ptr()), 0, at, at + 8)
        _ = v^  # (read by the call through its addresses)
        if rc != 0 and rc != CLI_NOTICED:
            return self.refusal()
        rc = self.handle.get_function[Int]("mojolearn_estimator_method")(
            Int(name.unsafe_ptr()), Int(what.unsafe_ptr()), 0, 0, 0, 0, at + 16, 0, 0, 0, 0, 0, at + 24)
        if rc == 0:
            var flags = words[3] + 1 if words[3] >= 0 else 0
            rc = self.handle.get_function[Int]("mojolearn_member_call_named")(
                words[0], words[1], words[2], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, flags, 0, at + 32)
        _ = len(name)
        _ = len(what)
        # (the refusal is read before the state is freed: the free is another call)
        var answer = self._answer(rc, words[4])
        _ = self.handle.get_function[Int]("mojolearn_member_free")(words[0], words[1])
        return answer^
