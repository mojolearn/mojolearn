# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.catalog behind the C interface: the table "mojolearn.catalog.functions.v1" (core/schema/functions/catalog.json).

  1 search        the operations that hold the words of a question and pass its filters (catalog/search.mojo)
  2 describe      one operation's entry, with a language's view of it (catalog/describe.mojo)
  3 installed     what the package is, and whether its catalog is this library's (catalog/installed.mojo)
  4 example       a recipe, or an operation's short program (catalog/describe.mojo)
  5 portability   which saved things move between languages, devices, vendors and versions (catalog/portability.mojo)
  6 validate      which step of a composition described as JSON does not fit the ones before it (catalog/composition.mojo)
  7 solvers       the optimizers that fit a problem stated by its properties (catalog/solvers.mojo)

Every answer is ONE TEXT, never empty, that a command line prints as it is.

THE REQUEST (CATALOG_FN_ADDRESSES, _INTS; no float): address k and int k are text k's bytes and their count, 0 for None:
  0 query (search, example), path (describe), what (portability), composition (validate), properties (solvers)
  1 domain (search), language (describe, example), from_language (portability)
  2 facets (search), to_language (portability)
  3 from_device, 4 to_device, 5 from_vendor, 6 to_vendor, 7 supported, 8 where (portability)
  9 directory (every one)
  ints 10 as_json, 11 limit, 12 device (0 None, 1 gpu, 2 cpu) or, of solvers, dimension (0 None), 13 mode (0 None, 1 identical, 2 fast), 14 differentiable and
  15 composable (-1 None, 0, 1), 16 kind (0 None, 1 function, 2 estimator)

THE UNIT reads data files and nothing else: no family imports it and it imports none, so an edit here rebuilds one library. Host work on
every column: there is nothing to compute. The one state is the kept index (catalog/kept.mojo)."""
from core.fn_f5_shared import F5IntPtr, f5_ints, f5_lent_text, f5_mint, f5_text_field
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from catalog.composition import catalog_validate
from catalog.describe import catalog_describe, catalog_example
from catalog.installed import catalog_installed
from catalog.kept import CatalogIndex, catalog_index_kept, catalog_index_read
from catalog.place import catalog_directory
from catalog.portability import catalog_portability, where_pairs
from catalog.search import SearchFilter, catalog_search, facet_bit, facets_asked
from catalog.solvers import catalog_solvers

comptime CATALOG_FN_ABI = "mojolearn.catalog.functions.v1"
comptime CATALOG_FN_SEARCH = 1
comptime CATALOG_FN_DESCRIBE = 2
comptime CATALOG_FN_INSTALLED = 3
comptime CATALOG_FN_EXAMPLE = 4
comptime CATALOG_FN_PORTABILITY = 5
comptime CATALOG_FN_VALIDATE = 6
comptime CATALOG_FN_SOLVERS = 7
comptime CATALOG_FN_OPERATION_COUNT = 8  # one past the highest code
comptime CATALOG_FN_OPERATIONS = "1 search -;2 describe -;3 installed -;4 example -;5 portability -;6 validate -;7 solvers -"
comptime CATALOG_FN_ADDRESSES = 10
comptime CATALOG_FN_INTS = 17
comptime CATALOG_FN_FLOATS = 0

comptime _T_DIRECTORY = 9
comptime _I_JSON = 10
comptime _I_LIMIT = 11
comptime _I_DEVICE = 12
comptime _I_DIMENSION = 12  # (solvers asks of no device)
comptime _I_MODE = 13
comptime _I_DIFFERENTIABLE = 14
comptime _I_COMPOSABLE = 15
comptime _I_KIND = 16
#: portability's texts 0 .. 7 are these columns of its records, in this order
comptime _PORTABILITY_COLUMNS = "what,from_language,to_language,from_device,to_device,from_vendor,to_vendor,supported"
comptime _T_WHERE = 8


def _text(a: F5IntPtr, q: F5IntPtr, k: Int) raises -> String:
    """Text k of the request, "" for None."""
    return f5_lent_text(a[unsafe_offset=k], q[unsafe_offset=k])


def _asked(held: CatalogIndex, a: F5IntPtr, q: F5IntPtr) raises -> SearchFilter:
    """The search's filters: every facet by its name in facets.tsv."""
    var asked = SearchFilter()
    asked.domain = _text(a, q, 1)
    asked.need = facets_asked(held.facets, _text(a, q, 2))
    var device = q[unsafe_offset=_I_DEVICE]
    if device != 0:
        asked.need |= facet_bit(held.facets, "gpu" if device == 1 else "cpu")
    var mode = q[unsafe_offset=_I_MODE]
    if mode != 0:
        asked.need |= facet_bit(held.facets, "identical" if mode == 1 else "fast")
    var differentiable = q[unsafe_offset=_I_DIFFERENTIABLE]
    if differentiable == 1:
        asked.need |= facet_bit(held.facets, "differentiable")
    elif differentiable == 0:
        asked.bar |= facet_bit(held.facets, "differentiable")
    var composable = q[unsafe_offset=_I_COMPOSABLE]
    if composable == 1:
        asked.need |= facet_bit(held.facets, "composable")
    elif composable == 0:
        asked.bar |= facet_bit(held.facets, "composable")
    var kind = q[unsafe_offset=_I_KIND]
    if kind != 0:
        asked.kind = String("function") if kind == 1 else String("estimator")
    return asked^


def _of_index(operation: Int, held: CatalogIndex, a: F5IntPtr, q: F5IntPtr) raises -> String:
    """The answer of an operation that reads the index."""
    var as_json = q[unsafe_offset=_I_JSON] != 0
    var first = _text(a, q, 0)
    if operation == CATALOG_FN_SEARCH:
        return catalog_search(held.index, held.facets, first, _asked(held, a, q), q[unsafe_offset=_I_LIMIT], as_json)
    if operation == CATALOG_FN_DESCRIBE:
        return catalog_describe(held, first, _text(a, q, 1), as_json)
    if operation == CATALOG_FN_VALIDATE:
        var device = q[unsafe_offset=_I_DEVICE]
        return catalog_validate(held, first, String("") if device == 0 else (String("gpu") if device == 1 else String("cpu")))
    return catalog_example(held, first, _text(a, q, 1), as_json)


def _portability(directory: String, a: F5IntPtr, q: F5IntPtr) raises -> String:
    var names = List[String]()
    var values = List[String]()
    var columns = String(_PORTABILITY_COLUMNS).split(",")
    for k in range(len(columns)):  # small-loop(the named filters: eight)
        var value = _text(a, q, k)
        if value.byte_length() > 0:
            names.append(String(columns[k]))
            values.append(value^)
    where_pairs(_text(a, q, _T_WHERE), names, values)
    return catalog_portability(directory, names, values, q[unsafe_offset=_I_JSON] != 0)


def catalog_answer(operation: Int, a: F5IntPtr, q: F5IntPtr) raises -> String:
    """The text of one call (module note)."""
    var given = _text(a, q, _T_DIRECTORY)
    var directory = catalog_directory(given)
    if operation == CATALOG_FN_INSTALLED:
        return catalog_installed(directory, q[unsafe_offset=_I_JSON] != 0)
    if operation == CATALOG_FN_PORTABILITY:
        return _portability(directory, a, q)
    if operation == CATALOG_FN_SOLVERS:
        return catalog_solvers(directory, _text(a, q, 0), q[unsafe_offset=_I_DIMENSION], q[unsafe_offset=_I_LIMIT],
                               q[unsafe_offset=_I_JSON] != 0)
    if (operation != CATALOG_FN_SEARCH and operation != CATALOG_FN_DESCRIBE and operation != CATALOG_FN_EXAMPLE
            and operation != CATALOG_FN_VALIDATE):
        raise Error("RuntimeError: mojolearn catalog entry: unknown operation " + String(operation))
    if given.byte_length() == 0:
        var kept = catalog_index_kept(directory)
        if kept[].directory == directory:
            return _of_index(operation, kept[], a, q)
    var held = catalog_index_read(directory)
    return _of_index(operation, held, a, q)


def catalog_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                        sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.catalog.functions.v1" (module note)."""
    try:
        if na != CATALOG_FN_ADDRESSES or np != CATALOG_FN_INTS or nf != CATALOG_FN_FLOATS or not aa or not pp or not result:
            raise Error("RuntimeError: mojolearn catalog entry: the request layout differs")
        var texts: List[String] = [catalog_answer(operation, f5_ints(aa), f5_ints(pp))]
        var fields = List[ResultArray]()
        fields.append(f5_text_field("text", texts, 0))
        f5_mint(fields^, result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
