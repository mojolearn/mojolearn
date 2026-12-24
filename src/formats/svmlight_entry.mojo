# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF THE SVMLIGHT READER AND WRITER (lane w818, 2026-12-24): the table "mojolearn.svmlight.functions.v1"
(formats/function_rows_svmlight.mojo routes it; core/schema/functions/datasets_svmlight.json describes it):
`datasets.load_svmlight_file`, `load_svmlight_files` and `dump_svmlight_file`, over formats/svmlight.mojo.

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (SVMLIGHT_FN_ADDRESSES): 0 the path, or the paths joined by chr(31); 1 X; 2 y; 3 query_id; 4 comment
  ints (SVMLIGHT_FN_INTS): 0 the path's bytes, 1 the paths' count, 2 n_features, 3 given, 4 dtype (0 float64, 1 float32),
    5 multilabel, 6 zero_based (0, 1, 2 'auto'), 7 query_id asked, 8 offset, 9 length; the writer's: 10 X's dtype word,
    11 n, 12 d, 13 y's dtype word, 14, 15 its rows and columns, 16 query_id's count, 17 comment's bytes, 18 comment given
THE RESULT: the reader's fields (the schema's names); the writer has none.

A file is read and written on the host on every column. Once per call; no state."""
from core.fn_entry_kit import (
    FnIntPtr, FnResult, fn_lent, fn_text, FN_F32, FN_F64, FN_I32, FN_I64,
)
from core.fn_words import fn_given
from core.host_parallel import host_parallelize
from core.member_csr_input import MEMBER_LAYOUT_SPARSE
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.sparse_admit import SPARSE_COO, SparseDesc, sparse_admit_csr32, sparse_desc_read
from formats.formats_io import mi_file_unzipped
from formats.svmlight import SVM_WRITE_PART, SvmPart, svm_g16, svm_read

comptime SVMLIGHT_FN_ABI = "mojolearn.svmlight.functions.v1"
comptime SVMLIGHT_FN_LOAD = 0
comptime SVMLIGHT_FN_LOAD_FILES = 1
comptime SVMLIGHT_FN_DUMP = 2
comptime SVMLIGHT_FN_OPERATION_COUNT = 3
comptime SVMLIGHT_FN_OPERATIONS = "0 load_svmlight_file -;1 load_svmlight_files -;2 dump_svmlight_file -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime SVMLIGHT_FN_ADDRESSES = 5
comptime SVMLIGHT_FN_INTS = 19
comptime SVMLIGHT_FN_FLOATS = 0


def _paths(a: FnIntPtr, q: FnIntPtr, several: Bool) raises -> List[String]:
    var held = List[String]()
    if not several:
        held.append(fn_text(a[0], q[0]))
        return held^
    var joined = fn_text(a[0], q[0])
    for part in joined.split("\x1f"):  # small-loop(the files)
        held.append(String(part))
    return held^


def _load(several: Bool, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """scikit-learn's load_svmlight_files over the files in turn: the heuristic of zero_based='auto' and the number of
    features are taken from all of them. One file answers X, y and query_id; several answer X with their rows one file
    after the other, y a list of one array a file and query_id."""
    var paths = _paths(a, q, several)
    if several and q[1] < 1:
        raise Error("ValueError: load_svmlight_files: files holds no path")
    var offset = q[8]
    var length = q[9]
    var based = q[6]
    if offset != 0 or length > 0:
        if based == 2:
            based = 1
        if not fn_given(q, 3):
            raise Error("ValueError: n_features is required when offset or length is specified.")
    var multilabel = q[5] != 0
    var whole = SvmPart()
    var rows_end = List[Int]()  # each file's last row, plus one
    var least_positive = True  # (every file's least index is above 0: one-based, as 'auto' reads it)
    for k in range(len(paths)):  # driver-loop: over the files
        if paths[k].endswith(".bz2"):
            raise Error("NotImplementedError: load_svmlight_file: a bzip2 file is not read here: '" + paths[k]
                        + "'; unpack it, or give it as a gzip file")
        var data = mi_file_unzipped(paths[k])
        var part = svm_read(data, multilabel, based != 0, q[7] != 0, offset, length)
        # the indices of a sample ascend, so a sample's first is its least
        var before = 0
        var empty = len(part.indices) == 0
        for i in range(len(part.ends)):  # driver-loop: over the samples (their first index)
            if part.ends[i] > before and part.indices[before] == 0:
                least_positive = False
            before = part.ends[i]
        least_positive = least_positive and not empty
        if k == 0:
            swap(whole, part)
        else:
            whole.join(part)
        rows_end.append(whole.samples())
    var shift = 1 if based == 0 or (based == 2 and least_positive) else 0
    var most = -1
    var last = 0
    for i in range(len(whole.ends)):  # driver-loop: over the samples (their last index)
        if whole.ends[i] > last:
            most = max(most, whole.indices[whole.ends[i] - 1])
        last = whole.ends[i]
    var needed = max(most - shift, 0) + 1
    var features = needed
    if fn_given(q, 3):
        features = q[2]
        if features < needed:
            raise Error("ValueError: n_features was set to " + String(features) + ", but input file contains "
                        + String(needed) + " features")
    if features > 2147483647:
        raise Error("ValueError: load_svmlight_file: a column index above 2147483646 does not fit the CSR matrix's int32 "
                    + "indices")
    var n = whole.samples()
    var nnz = len(whole.values)
    var narrow = q[4] == 1
    var fields = FnResult(
        [String("X.indptr"), String("X.indices"), String("X.data"), String("X.shape"), String("y"), String("y_ends"),
         String("y_multilabel"), String("query_id")],
        [FN_I64, FN_I32, FN_F32 if narrow else FN_F64, FN_I64, FN_F64, FN_I64, FN_F64, FN_I64])
    var indptr = fn_lent[DType.int64](fields.alloc(0, [n + 1]), n + 1)
    indptr[0] = Int64(0)
    for i in range(n):  # driver-loop: over the CSR row offsets
        indptr[i + 1] = Int64(whole.ends[i])
    var indices = fn_lent[DType.int32](fields.alloc(1, [nnz]), nnz)
    var data_at = fields.alloc(2, [nnz])
    var parts = max(1, min(nnz // 65536, 64))
    var chunk = (nnz + parts - 1) // parts

    def _copy(t: Int) {imm whole, imm indices, imm data_at, imm narrow, imm shift, imm nnz, imm chunk}:
        var wide = fn_lent[DType.float64](0 if narrow else data_at, nnz)
        var short = fn_lent[DType.float32](data_at if narrow else 0, nnz)
        for e in range(t * chunk, min(nnz, (t + 1) * chunk)):  # native data loop (this task's stored values)
            indices[e] = Int32(whole.indices[e] - shift)
            if narrow:
                short[e] = Float32(whole.values[e])
            else:
                wide[e] = whole.values[e]

    host_parallelize(_copy, parts)
    fields.alloc_ints(3, [2], [n, features])
    var labels = len(whole.labels)
    var y = fn_lent[DType.float64](fields.alloc(6 if multilabel else 4, [labels]), labels)
    for i in range(labels):  # driver-loop: over the labels (one a sample; read off the file's text)
        y[i] = whole.labels[i]
    if multilabel:
        fields.alloc_ints(5, [n], whole.label_ends)
    elif several:
        fields.alloc_ints(5, [len(rows_end)], rows_end)
    if q[7] != 0:
        var queries = fn_lent[DType.int64](fields.alloc(7, [len(whole.queries)]), len(whole.queries))
        for i in range(len(whole.queries)):  # driver-loop: over the query numbers
            queries[i] = whole.queries[i]
    return fields.mint()


# ---------------------------------------------------------------- the writer


struct _Column(Copyable, Movable):
    """An array of the caller's as the writer prints it: '%d' for integers, '%.16g' for the rest."""
    var address: Int
    var dtype: Int
    var count: Int

    def __init__(out self, address: Int, dtype: Int, count: Int) raises:
        self.address = address
        self.dtype = dtype & 255
        self.count = count
        if self.dtype != FN_F32 and self.dtype != FN_F64 and self.dtype != FN_I32 and self.dtype != FN_I64:
            raise Error("TypeError: dump_svmlight_file: float32, float64, int32 and int64 arrays are written, got dtype "
                        + "code " + String(self.dtype))

    def zero(self, i: Int) -> Bool:
        if self.dtype == FN_F32:
            return fn_lent[DType.float32](self.address, self.count)[i] == Float32(0)
        if self.dtype == FN_F64:
            return fn_lent[DType.float64](self.address, self.count)[i] == 0.0
        if self.dtype == FN_I32:
            return fn_lent[DType.int32](self.address, self.count)[i] == Int32(0)
        return fn_lent[DType.int64](self.address, self.count)[i] == Int64(0)

    def text(self, i: Int) -> String:
        if self.dtype == FN_F32:
            return svm_g16(Float64(fn_lent[DType.float32](self.address, self.count)[i]))
        if self.dtype == FN_F64:
            return svm_g16(fn_lent[DType.float64](self.address, self.count)[i])
        if self.dtype == FN_I32:
            return String(Int(fn_lent[DType.int32](self.address, self.count)[i]))
        return String(Int(fn_lent[DType.int64](self.address, self.count)[i]))


struct _Rows(Movable):
    """X (or a label matrix) as the writer reads it: dense rows, or a CSR's; `pos` a transposed CSC's entries in the
    caller's order."""
    var sparse: Bool
    var cols: Int
    var values: _Column
    var indptr: List[Int32]
    var indices: List[Int32]
    var pos: List[Int32]
    var converted: List[Float32]

    def __init__(out self, address: Int, dtype: Int, rows: Int, cols: Int) raises:
        self.sparse = (dtype & MEMBER_LAYOUT_SPARSE) != 0
        self.cols = cols
        self.indptr = List[Int32]()
        self.indices = List[Int32]()
        self.pos = List[Int32]()
        self.converted = List[Float32]()
        if not self.sparse:
            self.values = _Column(address, dtype, rows * cols)
            return
        var d = sparse_desc_read(address, rows, cols, "dump_svmlight_file")
        # (a COO matrix's repeated entries are summed, in float32; a CSR's or CSC's values are read as given)
        var summed = d.layout == SPARSE_COO
        var held = sparse_admit_csr32(d, "dump_svmlight_file", summed, not summed, False)
        var indptr = fn_lent[DType.int32](held.block[0], rows + 1)
        for i in range(rows + 1):  # driver-loop: over the CSR row offsets
            self.indptr.append(indptr[i])
        var nnz = Int(self.indptr[rows])
        var indices = fn_lent[DType.int32](held.block[1], nnz)
        for e in range(nnz):  # driver-loop: over the CSR's columns (kept past the admission)
            self.indices.append(indices[e])
        if summed:
            var words = fn_lent[DType.float32](held.block[2], nnz)
            for e in range(nnz):  # driver-loop: over a COO matrix's summed values
                self.converted.append(words[e])
            self.values = _Column(Int(self.converted.unsafe_ptr()), FN_F32, nnz)
        else:
            swap(self.pos, held.pos)
            self.values = _Column(d.data, d.data_dtype, d.nnz)
        _ = held^  # read above

    def row(self, i: Int, base: Int, mut text: String):
        """` index:value` of each stored value of row i."""
        if self.sparse:
            for e in range(Int(self.indptr[i]), Int(self.indptr[i + 1])):  # native data loop (one row's stored values)
                var at = Int(self.pos[e]) if len(self.pos) > 0 else e
                text += " " + String(Int(self.indices[e]) + base) + ":" + self.values.text(at)
            return
        for j in range(self.cols):  # native data loop (one row's values)
            if not self.values.zero(i * self.cols + j):
                text += " " + String(j + base) + ":" + self.values.text(i * self.cols + j)

    def labels(self, i: Int) -> String:
        """The columns row i holds a value in, joined by commas."""
        var text = String()
        if self.sparse:
            for e in range(Int(self.indptr[i]), Int(self.indptr[i + 1])):  # native data loop (one row's stored labels)
                if not self.values.zero(Int(self.pos[e]) if len(self.pos) > 0 else e):
                    text += (String(",") if text.byte_length() > 0 else String()) + String(Int(self.indices[e]))
            return text
        for j in range(self.cols):  # native data loop (one row's labels)
            if not self.values.zero(i * self.cols + j):
                text += (String(",") if text.byte_length() > 0 else String()) + String(j)
        return text


def _dump(a: FnIntPtr, q: FnIntPtr) raises:
    """`dump_svmlight_file(X, y, f, *, zero_based=True, comment=None, query_id=None, multilabel=False)`."""
    var path = fn_text(a[0], q[0])
    var n = q[11]
    var multilabel = q[5] != 0
    if q[14] != n:
        raise Error("ValueError: X.shape[0] and y.shape[0] should be the same, got " + String(n) + " and "
                    + String(q[14]) + " instead.")
    if not multilabel and q[15] != 1:
        raise Error("ValueError: expected y of shape (n_samples,), got (" + String(q[14]) + ", " + String(q[15]) + ")")
    if a[3] != 0 and q[16] != n:
        raise Error("ValueError: expected query_id of shape (n_samples,), got (" + String(q[16]) + ",)")
    var base = 0 if q[6] != 0 else 1
    var x = _Rows(a[1], q[10], n, q[12])
    var y = _Rows(a[2], q[13], n, q[15])
    if not multilabel and y.sparse:
        raise Error("ValueError: expected y of shape (n_samples,), got a sparse matrix; give multilabel=True for a label "
                    + "matrix")
    var queries = fn_lent[DType.int64](a[3], q[16] if a[3] != 0 else 0)
    # the rows in parts, one text a part over the host's cores, written in order
    var step = max(1, SVM_WRITE_PART // max(1, x.cols if not x.sparse else x.values.count // max(n, 1)))
    var parts = (n + step - 1) // step
    var texts = List[String](length=max(parts, 1), fill=String())

    def _write(t: Int) {mut texts, imm x, imm y, imm queries, imm multilabel, imm base, imm n, imm step}:
        var text = String()
        for i in range(t * step, min(n, (t + 1) * step)):  # native data loop (this part's rows)
            text += y.labels(i) if multilabel else y.values.text(i)
            if len(queries) > 0:
                text += " qid:" + String(Int(queries[i]))
            var before = text.byte_length()
            x.row(i, base, text)
            text += " \n" if text.byte_length() == before else "\n"  # (scikit-learn's blank before the features)
        texts[t] = text^

    host_parallelize(_write, parts, max(x.values.count, 1))
    var head = String()
    if q[17] > 0:
        head += "# Generated by dump_svmlight_file from Mojolearn\n# Column indices are "
        head += ("zero" if base == 0 else "one") + "-based\n#\n"
        var comment = fn_text(a[4], q[17])
        for line in comment.splitlines():  # small-loop(the comment's lines)
            head += "# " + String(line) + "\n"
    try:
        with open(path, "w") as handle:
            handle.write(head)
            for t in range(parts):  # driver-loop: over the parts, in order
                handle.write(texts[t])
    except error:
        raise Error("OSError: cannot write '" + path + "': " + String(error))


def svmlight_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                         sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.svmlight.functions.v1" (module note)."""
    try:
        if (na != SVMLIGHT_FN_ADDRESSES or np != SVMLIGHT_FN_INTS or nf != SVMLIGHT_FN_FLOATS or not aa or not pp
                or not result):
            raise Error("RuntimeError: mojolearn svmlight entry: the request layout differs")
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var word = 0
        if operation == SVMLIGHT_FN_LOAD or operation == SVMLIGHT_FN_LOAD_FILES:
            word = _load(operation == SVMLIGHT_FN_LOAD_FILES, a, q)
        elif operation == SVMLIGHT_FN_DUMP:
            _dump(a, q)
        else:
            raise Error("RuntimeError: mojolearn svmlight entry: unknown operation " + String(operation))
        FnIntPtr(unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
