# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE READ svmlight FILE AS A CALL'S ANSWER (lane w818, 2026-12-24; formats/svmlight_entry.mojo): its CSR matrix, labels
and query numbers as fields of the RESULT. `load_svmlight_file` answers one file's as its outputs; `load_svmlight_files`
answers scikit-learn's flat list [X1, y1, X2, y2, ...] (with query_id [X1, y1, q1, ...]) in the core's one nested form
(core/result_array.mojo ResultNesting): the output `files` a LIST whose items are arrays, or a matrix as its four parts
"files.<i>.data", ".indices", ".indptr", ".shape", or with several labels a sample a list of tuples. Once per file."""
from core.fn_entry_kit import FnResult, fn_lent, FN_F32, FN_F64, FN_I32, FN_I64
from core.host_parallel import host_parallelize
from core.result_array import ResultNesting
from formats.svmlight import SvmPart


def _new(mut fields: FnResult, var name: String, dtype: Int, count: Int) raises -> Int:
    """A new vector field of `count` elements: where its words go."""
    var which = fields.named(name^, dtype)
    return fields.alloc(which, [count])


def svm_matrix_fields(mut fields: FnResult, name: String, part: SvmPart, features: Int, shift: Int, narrow: Bool) raises:
    """The CSR matrix `name`: int64 offsets, int32 columns less `shift`, the values as float64, or float32 when
    `narrow`, and the shape."""
    var n = part.samples()
    var nnz = len(part.values)
    var indptr = fn_lent[DType.int64](_new(fields, name + ".indptr", FN_I64, n + 1), n + 1)
    indptr[0] = Int64(0)
    for i in range(n):  # driver-loop: over the CSR row offsets
        indptr[i + 1] = Int64(part.ends[i])
    var indices = fn_lent[DType.int32](_new(fields, name + ".indices", FN_I32, nnz), nnz)
    var data_at = _new(fields, name + ".data", FN_F32 if narrow else FN_F64, nnz)
    var tasks = max(1, min(nnz // 65536, 64))
    var chunk = (nnz + tasks - 1) // tasks

    def _copy(t: Int) {imm part, imm indices, imm data_at, imm narrow, imm shift, imm nnz, imm chunk}:
        var wide = fn_lent[DType.float64](0 if narrow else data_at, nnz)
        var short = fn_lent[DType.float32](data_at if narrow else 0, nnz)
        for e in range(t * chunk, min(nnz, (t + 1) * chunk)):  # native data loop (this task's stored values)
            indices[e] = Int32(part.indices[e] - shift)
            if narrow:
                short[e] = Float32(part.values[e])
            else:
                wide[e] = part.values[e]

    host_parallelize(_copy, tasks)
    var shape = fields.named(name + ".shape", FN_I64)
    fields.alloc_ints(shape, [2], [n, features])


def svm_label_field(mut fields: FnResult, name: String, part: SvmPart, first: Int, end: Int) raises:
    """Labels [first, end) of the file as the float64 vector `name`."""
    var y = fn_lent[DType.float64](_new(fields, name.copy(), FN_F64, end - first), end - first)
    for i in range(end - first):  # driver-loop: over the labels (read off the file's text)
        y[i] = part.labels[first + i]


def svm_query_field(mut fields: FnResult, name: String, part: SvmPart) raises:
    """The file's query numbers as the int64 vector `name`."""
    var count = len(part.queries)
    var queries = fn_lent[DType.int64](_new(fields, name.copy(), FN_I64, count), count)
    for i in range(count):  # driver-loop: over the query numbers
        queries[i] = part.queries[i]


def svm_files_fields(mut fields: FnResult, parts: List[SvmPart], features: Int, shift: Int, narrow: Bool, multilabel: Bool,
                     queries: Bool) raises:
    """The flat list of every file's matrix, labels and (`queries`) query numbers, with its nesting."""
    var nesting = ResultNesting()
    var item = 0
    for k in range(len(parts)):  # driver-loop: over the files
        svm_matrix_fields(fields, "files." + String(item), parts[k], features, shift, narrow)
        var labels = "files." + String(item + 1)
        if multilabel:
            var first = 0
            for i in range(parts[k].samples()):  # driver-loop: over the samples (a tuple of labels each)
                var end = parts[k].label_ends[i]
                var sample = labels + "." + String(i)
                svm_label_field(fields, sample, parts[k], first, end)
                nesting.as_tuple(sample, end - first)
                first = end
            nesting.as_list(labels, parts[k].samples())
        else:
            svm_label_field(fields, labels, parts[k], 0, len(parts[k].labels))
        item += 2
        if queries:
            svm_query_field(fields, "files." + String(item), parts[k])
            item += 1
    nesting.as_list(String("files"), item)
    var forms = nesting.fields()
    for k in range(len(forms)):  # small-loop(the three nesting fields)
        fields.fields.append(forms[k].copy())
