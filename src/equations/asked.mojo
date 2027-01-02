# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT AN INDEX REDUCTION AND THE CONSERVED QUANTITIES ASK OF OTHER FAMILIES, each a public function called by its name through the C interface as a
caller calls it (core/verify_c.mojo), so that no second copy of it stands here and an edit of it rebuilds nothing here:
  linalg.qr                     with pivoting: the order in which a matrix's columns are taken (`pivot_columns`)
  optimize.root                 a root of a program (`root_of`)
  kinetics.network_structure    the whole-number left null space of a whole-number matrix, a network's conservation laws (`whole_laws`)
On a GPU library the first two run there; the few words of a model's structure go in from the host and come back. Once a choice of states, once a start,
once or twice a search for conserved quantities; every answer and the objective made are freed on every way out. No state."""
from core.c_array_block import CArrayBlock
from core.device_lent import lent_home
from core.fn_f5_shared import f5_read
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.member_schema_types import SCHEMA_VALUE_BOOL, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_TEXT, SchemaValue
from core.result_store import result_at, result_field
from core.verify_c import verify_c_free, verify_c_function_call, verify_c_function_find, verify_c_new, verify_c_result_free
from usermodel.lower import UmRecord
from usermodel.record_value import um_record_tree


def _home[D: DType](handle: Int, name: String, count: Int) raises -> List[Scalar[D]]:
    """The first `count` numbers of an answer's field."""
    var kept = result_at(handle)
    ref made = kept[].arrays[result_field(kept, name)]
    return lent_home[D](made.device_word(0), count) if made.on_device() else f5_read[D](made, count)


def pivot_columns(matrix: List[Float32], rows: Int, cols: Int, mut sizes: List[Float64]) raises -> List[Int]:
    """The columns of a matrix (`rows` by `cols`, rows at most cols) in the order of QR with pivoting, the one with the longest part at right angles to
    those before it next; `sizes`: how long that part was, of the first `rows`."""
    var keys: List[String] = [String("mode"), String("pivoting")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("r")))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0, Int64(1), String("")))
    var block = CArrayBlock()
    var dims: List[Int] = [rows, cols]
    block.add(String("a"), Int(matrix.unsafe_ptr()), MEMBER_F32, dims)
    var handle = verify_c_function_call(verify_c_function_find(String("linalg.qr")), keys, values, block.keys, block.datas, block.ranks, block.shapes,
                                        block.dtypes, 0, 0)
    _ = len(block.extents)  # read through their addresses during the call
    _ = len(matrix)
    var order = List[Int](capacity=cols)
    try:
        var taken = _home[DType.int32](handle, String("P"), cols)
        for k in range(cols):  # small-loop(the columns)
            order.append(Int(taken[k]))
        var upper = _home[DType.float32](handle, String("R"), rows * cols)
        for k in range(rows):  # small-loop(the diagonal)
            sizes.append(Float64(abs(upper[k * cols + k])))
    except problem:
        verify_c_result_free(handle)
        raise problem^
    verify_c_result_free(handle)
    return order^


def whole_laws(taken: List[Int32], made: List[Int32], terms: Int, rows: Int) raises -> List[Int]:
    """A basis of the whole-number vectors l, `rows` numbers each, with l N = 0, N the matrix of a row a row and a column a term that `made` less
    `taken` is, both (terms, rows): a network's conservation laws, each so reduced that its first row stands in no other. In whole numbers, so exact."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    var block = CArrayBlock()
    var dims: List[Int] = [terms, rows]
    block.add(String("reactants"), Int(taken.unsafe_ptr()), MEMBER_I32, dims)
    block.add(String("products"), Int(made.unsafe_ptr()), MEMBER_I32, dims)
    var handle = verify_c_function_call(verify_c_function_find(String("kinetics.network_structure")), keys, values, block.keys, block.datas, block.ranks,
                                        block.shapes, block.dtypes, 0, 0)
    _ = len(block.extents)  # read through their addresses during the call
    _ = len(taken)
    _ = len(made)
    var laws = List[Int]()
    try:
        var rank = _home[DType.int32](handle, String("rank"), 1)
        var count = (rows - Int(rank[0])) * rows
        if count > 0:
            var words = _home[DType.int32](handle, String("conservation_laws"), count)
            for k in range(count):  # small-loop(the numbers of the laws)
                laws.append(Int(words[k]))
    except problem:
        verify_c_result_free(handle)
        raise problem^
    verify_c_result_free(handle)
    return laws^


def root_of(record: UmRecord, guess: List[Float32], mut found: List[Float32]) raises -> Bool:
    """A root of a program of as many numbers as it takes, from `guess`, into `found`; whether the iteration came to one."""
    var made = List[SchemaValue]()
    made.append(um_record_tree(record))
    var names: List[String] = [String("program")]
    var family = 0
    var state = verify_c_new(String("UserObjective"), names, made, family)
    var handle = 0
    var reached = False
    try:
        var keys: List[String] = [String("fun")]
        var values = List[SchemaValue]()
        values.append(SchemaValue(SCHEMA_VALUE_ESTIMATOR, 0.0, Int64(state), String("")))
        var block = CArrayBlock()
        var dims: List[Int] = [len(guess)]
        block.add(String("x0"), Int(guess.unsafe_ptr()), MEMBER_F32, dims)
        handle = verify_c_function_call(verify_c_function_find(String("optimize.root")), keys, values, block.keys, block.datas, block.ranks, block.shapes,
                                        block.dtypes, 0, 0)
        _ = len(block.extents)  # read through their addresses during the call
        _ = len(guess)
        found = _home[DType.float32](handle, String("x"), len(guess))
        var flag = _home[DType.uint8](handle, String("success"), 1)
        reached = flag[0] != 0
    except problem:
        if handle != 0:
            verify_c_result_free(handle)
        verify_c_free(family, state)
        raise problem^
    verify_c_result_free(handle)
    verify_c_free(family, state)
    return reached
