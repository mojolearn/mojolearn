# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FIELDS OF A RESULT AS VALUES, WITHOUT THE STORE (lane w57-decls, 2026-12-13): `ResultArray`, one field of a
result as a producer builds it; `ResultNesting`, the forms of a dotted result gathered while its fields are written;
the two helpers that shape a field; the notices' two reserved fields; and the result words every producer and reader
names (the TEXT dtype, the column-major layout word, the nesting and form words). Python-free.

Moved unchanged out of core/result_store.mojo, which keeps the store itself: the process-wide table of live results,
the handle words, mint / at / hold / release / drop and the reads that copy a field out. A unit whose code only BUILDS
fields (a member that answers its attributes, a state dict, a layer's result) and hands them to its caller imports
this module and compiles no store. core/result_store.mojo imports every name back, so an importer of that module
finds them where they were. The structs' fields, their order and their constructors are as they were: a result a
unit builds and another library reads has the same layout.

What this module imports is core/member_dtypes.mojo (dtype words and THE ONE DTYPE TABLE, a leaf that imports nothing;
2026-12-14: was core/member_abi.mojo, which re-exports the same names) and nothing else; it must stay so.
tools/ops/check_capi_header.py compares the form words below with the C header's.
"""
from core.member_dtypes import MEMBER_I64, MEMBER_DTYPE_MASK, member_dtype_bytes

#: Or-ed into a dst dtype word: the caller's buffer is column-major (core/member_host_door.mojo
#: MEMBER_LAYOUT_COLUMN_MAJOR, capi MOJOLEARN_LAYOUT_COLUMN_MAJOR; the same word, restated so this light file
#: imports no door).
comptime RESULT_LAYOUT_COLUMN_MAJOR = 256


#: A TEXT field (decision (a), lane W1C-CORE; core/member_schema_types.mojo SCHEMA_DTYPE_TEXT and capi
#: MOJOLEARN_DTYPE_TEXT, restated so this light file imports no schema module): `rows` NUL-ended UTF-8 values back
#: to back in `data` (cols 0); its size is its BYTES (`ResultArray.byte_count`), copied as stored.
comptime RESULT_DTYPE_TEXT = 5

#: lane w683 (ABI 17; task L3 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, Design 1 item 2): A DEVICE
#: FIELD. Or-ed into a RESULT field's dtype word (capi MOJOLEARN_LAYOUT_DEVICE 16384, the array block's device word:
#: core/member_host_door.mojo MEMBER_LAYOUT_DEVICE, restated so this leaf imports no door): the field's ELEMENTS live in
#: device memory the RESULT owns (a Program's run on device arrays given no output arrays: the core allocated each
#: output on the inputs' device). Its `data` then holds no element: it is the RESULT_DEVICE_WORDS int64 header below,
#: so ResultArray's layout (and every shared store holding it) is unchanged. A device field is read only through its
#: DLPack export (capi mojolearn_result_dlpack: kDLCUDA / kDLROCM over the device bytes, no copy); a host read, an
#: Arrow export and a digest of it are refused in words (core/result_store.mojo `result_copy`, core/interchange_out.mojo,
#: capi mojolearn_result_digest). Its device words are freed EXACTLY ONCE, by the last holder of the RESULT
#: (core/result_store.mojo `result_drop`: the handle's mojolearn_result_free or the last export's deleter), through
#: the free callback in its header (a function of the GPU library that made it: the store calls a word, it holds no
#: device code). The field is marked published (the device kernel published its float words, autograd/
#: program_device_execution.mojo `device_nan_words`), so the host publishing pass never reads the header.
comptime RESULT_LAYOUT_DEVICE = 16384
#: The header of a device field (int64 words of its `data`): [0] the device address of element 0, [1] its DLPack
#: device type (kDLCUDA 2, kDLROCM 10), [2] the device id, [3] the owner word the free callback takes, [4] the free
#: callback (`void (*)(int64_t owner)`, C ABI), [5] the element bytes of the field.
comptime RESULT_DEVICE_WORDS = 6


@always_inline
def result_item_bytes(dtype: Int) -> Int:
    """The bytes of one element of `dtype`, THE ONE DTYPE TABLE (core/member_abi.mojo `member_dtype_bytes`; audit-p3-f3a
    D1, audit-p3-n-prophet): F32 / I32 / U32 4, F64 / I64 / C64 / DATETIME_NS 8, U8 / I8 / TEXT 1, BF16 / F16 2, C128 16;
    0 for any other (ESTIMATOR, NONE: no element bytes). The dtype word's layout bits are NOT stripped here (a caller
    passes the code)."""
    if dtype < 0 or dtype > MEMBER_DTYPE_MASK:
        return 0
    return member_dtype_bytes(dtype)


#: The reserved RESULT fields of the notices a call leaves (audit-p3-f1b THE ONE LIST row 2; capi
#: mojolearn_result_notice): one TEXT value per notice and its category (1 UserWarning, 2 RuntimeWarning, 3
#: UndefinedMetricWarning: core/member_notice_category.mojo MEMBER_NOTICE_CATEGORY_*), in the order raised.
comptime RESULT_NOTICES = "notices"
comptime RESULT_NOTICE_CATEGORIES = "notice_categories"


def result_notices_append(mut fields: List[ResultArray], texts: List[String], categories: List[Int]):
    """The notices of one call appended to its RESULT's fields as the two reserved fields (nothing when there is none:
    a RESULT without notices has no such field). Once per call that raised a notice; the text bytes copied once."""
    var n = min(len(texts), len(categories))
    if n == 0:
        return
    var data = List[UInt8]()
    for i in range(n):  # small-loop(the notices of one call: a handful)
        var bytes = texts[i].as_bytes()
        for k in range(len(bytes)):  # small-loop(one notice's bytes)
            data.append(bytes[k])
        data.append(UInt8(0))
    fields.append(ResultArray(String(RESULT_NOTICES), RESULT_DTYPE_TEXT, 1, n, 0, data^))
    var words = List[UInt8](length=n * 8, fill=UInt8(0))
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()))
    for i in range(n):  # small-loop(the notices' categories)
        w[unsafe_offset=i] = Int64(categories[i])
    fields.append(ResultArray(String(RESULT_NOTICE_CATEGORIES), MEMBER_I64, 1, n, 0, words^))


#: THE WHERE-IT-RAN WORD (lane w927, joining the texts of lanes w911, w912, w913 and w922; core/host_ran.mojo THE WORD): the
#: reserved RESULT field by which an entry of a GPU library says that the call's body ran on the CPU and raised no notice
#: (a function of a few numbers, whose doc says so already: a notice would warn every caller). A "@" name: no output of any
#: function, so no adapter shows it and no digest lists it. One TEXT value, the reason, one clause. A session's record
#: reads it (autograd/function_node.mojo `fn_ran_gpu`); nothing else does.
comptime RESULT_RAN_ON_CPU = "@ran_on_cpu"


def result_ran_on_cpu(mut fields: List[ResultArray], why: String):
    """Appends the where-it-ran word to a RESULT's fields: this call's body ran on the CPU, `why` in one clause. The caller
    is an entry, under `comptime if HOST_RAN_REPORTS:` (core/host_ran.mojo), so a CPU library compiles none of it. Once per
    call of such a function; the clause's bytes copied once."""
    var data = List[UInt8](capacity=why.byte_length() + 1)
    var bytes = why.as_bytes()
    for k in range(len(bytes)):  # small-loop(one clause's bytes)
        data.append(bytes[k])
    data.append(UInt8(0))
    fields.append(ResultArray(String(RESULT_RAN_ON_CPU), RESULT_DTYPE_TEXT, 0, 1, 0, data^))


#: THE NESTING OF A DOTTED RESULT (lane core-state, 2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md rows 13 and 30): a
#: RESULT whose fields are one nested value flattened by DOTTED NAMES (an optimizer's state_dict: "state.0.exp_avg",
#: "param_groups.0.betas"; Adafactor's state: "0.row_var") carries its form here, so no adapter decides it:
#:   THE GRAMMAR  a field's name is its path, segments joined by "."; every path prefix is a container; a container is
#:                a mapping unless listed below; a segment of decimal digits in a mapping is an INTEGER key (torch's
#:                state[0]); a field of rank 0 is a scalar (a number), of rank >= 1 an array.
#:   "@nesting"        TEXT: the paths of every container or leaf whose form is not that default ("" the root)
#:   "@nesting_forms"  int64, one per path: RESULT_FORM_LIST (a list: its items the segments 0 .. count-1, in order),
#:                     RESULT_FORM_TUPLE (a tuple, the same items); for a LEAF (a rank-1 field) the field's elements as a
#:                     list / tuple of numbers (torch's param_groups[g]['params'] list, its 'betas' pair);
#:                     RESULT_FORM_MAPPING (count 0) an EMPTY mapping, which has no field of its own (audit core-forms)
#:   "@nesting_counts" int64, one per path: a container's item count (explicit: an item with no field is still
#:                     counted, empty); a leaf's element count
#: A RESULT without these fields is all mappings and arrays (every other dotted RESULT, unchanged). The fields are
#: written once per call that answers a nested value (a handful of paths), never inside a loop over data.
#: Lane wire5-core (interface version 14; WIRE_MOVE_CONTRACT.md A3): the three names start with "@", as every form field
#: the core writes ("@form", "@handles", "@names": core/member_result.mojo), so a RESULT_FORM_FIELDS mapping ("every
#: field not starting with '@'") never shows them as keys (core-state's open doubt). One rule for every reader.
comptime RESULT_NESTING = "@nesting"
comptime RESULT_NESTING_FORMS = "@nesting_forms"
comptime RESULT_NESTING_COUNTS = "@nesting_counts"
comptime RESULT_FORM_LIST = 1
comptime RESULT_FORM_TUPLE = 2
#: audit core-forms (an empty dict wrote no field, so a reader could not tell it from an absent value): a MAPPING listed
#: explicitly, count 0: an EMPTY mapping at that path (a non-empty mapping stays the default and is never listed)
comptime RESULT_FORM_MAPPING = 3
#: THE KEY SEGMENTS (audit core-forms; a dict key that is a non-whole float wrote its repr, whose "." split the path,
#: and a text key holding "." did the same): a segment the core writes from a CALLER'S KEY (a dict parameter's or a
#: nested value's key: mojolearn_estimator_get_params, mojolearn_estimator_present, a grid candidate) is encoded so
#: the dotted grammar above holds for every key: a TEXT key with each "%" written "%25" and each "." written "%2E"
#: (and "%s" before it when it is empty or all decimal digits: a text, not an integer key); an INT key its decimal
#: digits when 0 or more, else "%i" and its digits ("%i-1"); a FLOAT key "%r" and Python's repr with "." written "%2E"
#: ("%r0%2E5"); True "%T", False "%F", None "%N". A reader decodes a segment in that order (a whole-segment mark first,
#: then "%r" / "%i" / "%s", then "%2E" -> "." and "%25" -> "%"). Field names the core writes itself (outputs,
#: attributes, parameters) never hold "." or "%" and are unchanged
comptime RESULT_KEY_ESCAPE = "%"
#: lane adapters-thin (capi mojolearn_result_form): the "@form" field's name and the answer forms a RESULT may hold
#: without one (core/member_result.mojo RESULT_FORM_VALUE / _FIELDS, restated: that module imports this one), and
#: MOJOLEARN_RESULT_FORM_CSR (a "csr" container attribute: data, indices, indptr, shape)
comptime RESULT_FORM_FIELD = "@form"
comptime RESULT_ANSWER_VALUE = 0
comptime RESULT_ANSWER_FIELDS = 1
comptime RESULT_ANSWER_CSR = 5
comptime RESULT_SHARED_TABLE = 6


struct ResultNesting(Movable):
    """The non-default forms of one dotted RESULT, gathered while its fields are written (`as_list` / `as_tuple`),
    then appended as the three reserved fields (`fields`). Once per call that answers a nested value."""
    var paths: List[String]
    var forms: List[Int]
    var counts: List[Int]

    def __init__(out self):
        self.paths = List[String]()
        self.forms = List[Int]()
        self.counts = List[Int]()

    def as_list(mut self, path: String, count: Int):
        self.paths.append(path.copy())
        self.forms.append(RESULT_FORM_LIST)
        self.counts.append(count)

    def as_tuple(mut self, path: String, count: Int):
        self.paths.append(path.copy())
        self.forms.append(RESULT_FORM_TUPLE)
        self.counts.append(count)

    def as_empty_mapping(mut self, path: String):
        """An EMPTY mapping at `path` (RESULT_FORM_MAPPING, count 0): it has no field to show it (audit core-forms)."""
        self.paths.append(path.copy())
        self.forms.append(RESULT_FORM_MAPPING)
        self.counts.append(0)

    def fields(self) -> List[ResultArray]:
        """The three reserved fields (none when every form is the default), the DEEPEST paths first and the root ("")
        last, paths of one depth in the order they were gathered: a reader that builds its containers in this order
        always finds a container's items built (lane w712: was a sort by depth in Julia's and MATLAB's readers)."""
        var out = List[ResultArray]()
        var n = len(self.paths)
        if n == 0:
            return out^
        var depths = List[Int](capacity=n)  # the root 0, a path its segments
        var deepest = 0
        for i in range(n):  # small-loop(the nested value's listed paths: a handful)
            var depth = 0 if self.paths[i].byte_length() == 0 else 1 + self.paths[i].count(".")
            depths.append(depth)
            deepest = max(deepest, depth)
        var order = List[Int](capacity=n)
        for back in range(deepest + 1):  # small-loop(the depths, deepest first: a few)
            for i in range(n):  # small-loop(the listed paths)
                if depths[i] == deepest - back:
                    order.append(i)
        var text = List[UInt8]()
        for i in order:  # small-loop(the nested value's listed paths: a handful)
            var bytes = self.paths[i].as_bytes()
            for k in range(len(bytes)):  # small-loop(one path's bytes)
                text.append(bytes[k])
            text.append(UInt8(0))
        out.append(ResultArray(String(RESULT_NESTING), RESULT_DTYPE_TEXT, 1, n, 0, text^))
        var forms = List[UInt8](length=n * 8, fill=UInt8(0))
        var counts = List[UInt8](length=n * 8, fill=UInt8(0))
        var f = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(forms.unsafe_ptr()))
        var c = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))
        for i in range(n):  # small-loop(the listed paths)
            f[unsafe_offset=i] = Int64(self.forms[order[i]])
            c[unsafe_offset=i] = Int64(self.counts[order[i]])
        out.append(ResultArray(String(RESULT_NESTING_FORMS), MEMBER_I64, 1, n, 0, forms^))
        out.append(ResultArray(String(RESULT_NESTING_COUNTS), MEMBER_I64, 1, n, 0, counts^))
        return out^


struct ResultArray(Copyable, Movable):
    """One field of a result: its name (the Python field / return name), dtype (MEMBER_*), rank (0 scalar, 1
    vector, 2 matrix), `rows` x `cols` (`cols` 0: a vector; core/result_store.mojo's module note) and its bytes,
    row-major. `data` may hold
    more bytes than rows * max(cols, 1) elements (a data-sized output allocated at its bound): only that prefix is
    the field. ABI 9 RANKS (lane RECONCILE): a field of rank 3 .. 8 keeps every extent in `shape` (rows = shape[0],
    cols = the product of the others: its row-major flat view); `shape` is empty for rank 0-2 (no allocation)."""
    var name: String
    var dtype: Int
    var rank: Int
    var rows: Int
    var cols: Int
    var data: List[UInt8]
    var shape: List[Int]
    # lane w8-core: the TIME UNIT WORD of a DATETIME / TIMEDELTA field (core/function_call.mojo `function_unit_word`:
    # numpy's unit number | its multiplier << 8; capi mojolearn_result_fields word 14), -1 for every other field
    var unit: Int
    # 2026-12-17 (lane w451a-audit): True once the field's words went through the publishing pass (core/nan_canon.mojo:
    # every NaN word its format's one word): set by core/result_store.mojo `result_fields_publish`, or by a producer
    # that published the bytes itself (a core-held member output, core/member_host_door.mojo), so a mint never reads a
    # field twice. False for every new field
    var published: Bool

    def __init__(out self, var name: String, dtype: Int, rank: Int, rows: Int, cols: Int, var data: List[UInt8]):
        self.name = name^
        self.dtype = dtype
        self.rank = rank
        self.rows = rows
        self.cols = cols
        self.data = data^
        self.shape = List[Int]()
        self.unit = -1
        self.published = False

    @always_inline
    def on_device(self) -> Bool:
        """lane w683: the field's elements live in device memory (RESULT_LAYOUT_DEVICE in its dtype word; its `data` the
        RESULT_DEVICE_WORDS header). One bit test per read."""
        return self.dtype >= 0 and (self.dtype & RESULT_LAYOUT_DEVICE) != 0

    @always_inline
    def device_word(self, k: Int) -> Int:
        """Word k of a device field's header (RESULT_DEVICE_WORDS); 0 when the header is short (never for a field
        `result_device_field` built)."""
        if len(self.data) < 8 * (k + 1):
            return 0
        return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(self.data.unsafe_ptr()))[unsafe_offset=k])

    @always_inline
    def is_zero_width(self) -> Bool:
        """The field holds NO element by its shape (parity-api 2026-12-09: rows x 0, scikit-learn's (n, 0),
        core/member_abi.mojo MEMBER_COLS_ZERO_WIDTH): rank 2 or more with trailing extents that multiply to 0 (`cols`
        0; a vector is rank 1). Read from the shape, so a (B, 0) field is never read as a vector of B out of a
        placeholder whatever producer built it (lane core-owed-e). Lane core-owed-f: the `zero_width` mark every
        producer wrote beside the shape (always this same test) is deleted. Two compares per read."""
        return self.rank >= 2 and self.cols == 0

    def count(self) -> Int:
        """The field's element count (a TEXT field: its value count)."""
        if self.cols > 0:
            return self.rows * self.cols
        return 0 if self.is_zero_width() else self.rows  # parity-api: a zero-width field holds no element

    def byte_count(self) -> Int:
        """The field's bytes as a read copies them: a TEXT field's whole `data` (its NUL-ended values), else its
        element count times the element's bytes."""
        if self.dtype == RESULT_DTYPE_TEXT:
            return len(self.data)
        return self.count() * result_item_bytes(self.dtype)

    def extent(self, axis: Int) -> Int:
        """Extent `axis` (0 .. rank - 1): rows / cols for rank 0-2 (a scalar: 1), `shape[axis]` above."""
        if self.rank > 2:
            return self.shape[axis]
        if self.rank == 0:
            return 1
        return self.rows if axis == 0 else self.cols


# (Deleted: `result_text_utf8` and its `_utf8_step`, the scan of every RESULT's TEXT fields on every call. A text is
# checked once where it enters the core: core/text_utf8.mojo.)


def result_shaped(var name: String, dtype: Int, shape: List[Int], var data: List[UInt8]) -> ResultArray:
    """One field of `shape` (row-major: rank 0 a scalar, rank 1 a vector, rank 2 rows x cols, rank > 2 keeping every
    extent, its flat view rows x the product of the rest) over `data`. A field of rank 2 or more whose trailing extents
    multiply to 0 holds NO element (`is_zero_width()`; lane core-owed-b / core-owed-d: read as a vector of `rows`, a
    read copied `rows` elements out of a placeholder: linprog's (B, 0) fields, uninitialised bits each call). The one body of core/fn_f5_shared.mojo `f5_field` and core/fn_entry_kit.mojo `FnResult.alloc`.
    Once per field (at most 8 axes)."""
    var rank = len(shape)
    var rows = shape[0] if rank > 0 else 1
    var cols = 0
    if rank >= 2:
        cols = 1
        for k in range(1, rank):  # small-loop(the field's axes: at most 8)
            cols *= shape[k]
    var field = ResultArray(name^, dtype, rank, rows, cols, data^)
    if rank > 2:
        field.shape = shape.copy()
    return field^


def result_zero_width(var name: String, dtype: Int, rows: Int) -> ResultArray:
    """parity-api (2026-12-09): a ZERO-WIDTH field: rank 2, `rows` x 0, no element (scikit-learn's (n, 0); its reads:
    mojolearn_result_shape answers rank 2 and extents (rows, 0), mojolearn_result_get *cols MOJOLEARN_COLS_ZERO_WIDTH and
    copies nothing). Its data is the empty list. Once per such output."""
    return ResultArray(name^, dtype, 2, rows, 0, List[UInt8]())


def result_device_field(var name: String, dtype: Int, shape: List[Int], address: Int, dl_device: Int, device_id: Int,
                        owner: Int, free_word: Int) -> ResultArray:
    """lane w683 (RESULT_LAYOUT_DEVICE): a DEVICE FIELD of element dtype `dtype` and `shape` (as `result_shaped`) whose
    elements are at device `address` (DLPack device `dl_device`, id `device_id`), owned by `owner`, freed once by the
    callback at `free_word` with the RESULT's last holder. Its header is its `data`; it is marked published (module
    note). Once per output of a device run."""
    var header = List[UInt8](length=8 * RESULT_DEVICE_WORDS, fill=0)
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(header.unsafe_ptr()))
    w[unsafe_offset=0] = Int64(address)
    w[unsafe_offset=1] = Int64(dl_device)
    w[unsafe_offset=2] = Int64(device_id)
    w[unsafe_offset=3] = Int64(owner)
    w[unsafe_offset=4] = Int64(free_word)
    w[unsafe_offset=5] = Int64(member_dtype_bytes(dtype))
    var field = result_shaped(name^, dtype | RESULT_LAYOUT_DEVICE, shape, header^)
    field.published = True
    return field^
