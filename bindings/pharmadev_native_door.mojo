# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of `mojolearn.pharmadev`: `nca`, `bioequivalence` and `drm` (lane nf-pharmadev, 2026-12-01), reached from the
family's entry `x_pharmadev_call` (bindings/pharmadev_family_door.mojo, `_mojolearn_pharmadev_host`; codes
bindings/pharmadev_operation_names.mojo).

UNPACK: every argument admitted and refused by name here (shapes, names, ranges), the binding chosen once from
`numeric_mode` and `device` (`estimator_binding_device`), the subjects found from their IDs (one parallel pass;
NONMEM's rule: a new subject wherever the ID changes), per-subject values broadcast. RUN: pharmadev/pharmadev_api.mojo
`PdDriver` on the binding's `pharmadev_native_api_v1` table, the GIL released (one launch on a GPU image, every host
core on the CPU image); `bioequivalence` runs pharmadev/be_bodies.mojo on the host (CPU column only). PACK: one array
per result column in a dict, or the refusal of the first refused unit by name."""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.memory import unsafe_memcpy, bitcast
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setitem
from bindings.admitted_input_unpack import AdmittedBuf, admit_typed, admitted_unfilled
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.pharmadev_operation_names import PD_OPN_NCA, PD_OPN_BIOEQUIVALENCE, PD_OPN_DRM
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from providers.python.function_device_boundary_door import function_device_admit
from core.function_device import FunctionDevice, function_device_default
from core.host_parallel import host_parallelize
from providers.python.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_entry, neural_descriptor_connect_factory_once,
)
from pharmadev.pharmadev_api import PD_ABI, PD_COUNT, PdDriver, PdNcaRequest, PdDrcRequest
# Only the leaves of codes: the bodies stay out of the door's closure (be_bodies is host float64 and is the RUN of
# bioequivalence, called here directly).
from pharmadev.codes import (
    PD_AUC_LINEAR, PD_AUC_LINUP_LOGDOWN, PD_AUC_LINLOG, PD_ROUTE_EXTRAVASCULAR, PD_ROUTE_INTRAVASCULAR, PD_NCA_WORDS,
    PD_NCA_INTS, PD_ERR_TIME, PD_ERR_CONC, PD_DRC_LL4, PD_DRC_LL5, PD_DRC_EMAX, PD_DRC_SIGEMAX, PD_DRC_STATS,
    PD_DRC_INTS, PD_FIT_CONVERGED, PD_FIT_STATIONARY,
)
from pharmadev.be_bodies import (
    PD_BE_2X2, PD_BE_PAIRED, PD_BE_PARALLEL, PD_BE_WORDS, PD_BE_EQUIV, PD_BE_ERR_VALUE, PD_BE_ERR_SEQUENCE,
    pd_be_run,
)

comptime _BINDING = "_mojolearn_pharmadev"
#: Rows per host task of the ID scan.
comptime _PD_ROW_CHUNK = 16384
#: Subjects per host task of the per-subject value rows.
comptime _PD_SUBJECTS_PER_TASK = 512


@fieldwise_init
struct PdConnection(Movable):
    var provider: PythonObject
    var driver: PdDriver


def _connection(numeric_mode: PythonObject, device_word: PythonObject, name: String, context: PythonObject,
                b: PythonObject) raises -> PdConnection:
    """The binding of this call (its `numeric_mode` and `device`), its table connected once."""
    var device: FunctionDevice
    if device_word is None:
        device = function_device_default()
    else:
        device = function_device_admit(device_word, name, True, True, context, b)
    var binding = estimator_binding_device(device, numeric_mode, _BINDING, context, False)
    var factory = neural_descriptor_entry(binding, "pharmadev_native_api_v1")
    var provider = neural_descriptor_connect_factory_once(factory, String(PD_ABI), PD_COUNT)
    var driver = PdDriver(provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry)
    var mode = driver.mode()
    if mode != 0 and mode != 1:
        raise Error("pharmadev native provider: unsupported compiled numeric mode")
    return PdConnection(provider, driver^)


def _float(v: PythonObject, b: PythonObject) raises -> Float64:
    return Float64(py=py_call(b.float, v))


def _int(v: PythonObject, b: PythonObject) raises -> Int:
    return Int(py=py_call(b.int, v))


def _bool(v: PythonObject, b: PythonObject) raises -> Bool:
    return Bool(py=py_call(b.bool, v))


def _str(v: PythonObject, name: String, where: String, b: PythonObject) raises -> String:
    if py_type(v) is not b.str:
        raise Error("TypeError: " + where + ": " + name + " must be a string")
    return String(py=v)


@always_inline
def _nan32() -> Float32:
    """The quiet NaN word of an absent per-subject value (pharmadev/nca_bodies.mojo `pd_nan`, the same word)."""
    return bitcast[DType.float32](UInt32(0x7FC00000))


def _column(source: PythonObject, rows: Int, name: String, where: String, context: PythonObject) raises -> AdmittedBuf:
    """A float32 column of one value per row."""
    var buf = admit_typed(source, "<f4", -1, name, context)
    if len(buf.shape) != 1 or buf.shape[0] != rows:
        raise Error("ValueError: " + where + ": " + name + " must be a 1-D array with one value per row ("
                    + String(rows) + ")")
    return buf^


@fieldwise_init
struct PdGroups(Movable):
    """The units of a call: offsets (count + 1 words, ascending) and the ID of each unit."""
    var offsets: List[Int32]
    var ids: List[Int64]


def pd_groups(source: PythonObject, rows: Int, name: String, where: String, context: PythonObject) raises -> PdGroups:
    """A new unit wherever the ID changes (NONMEM's rule; one unit with ID 1 when there are no IDs). The changes are
    found in parallel: a count per task, the tasks' exclusive prefix, then each task places its changes in row order
    (the pkpd simulate door's scheme, the same offsets as one serial pass)."""
    var offsets = List[Int32]()
    offsets.append(Int32(0))
    var ids = List[Int64]()
    if source is None:
        ids.append(Int64(1))
        offsets.append(Int32(rows))
        return PdGroups(offsets^, ids^)
    var idb = admit_typed(source, "<i8", 1, name, context)
    if idb.shape[0] != rows:
        raise Error("ValueError: " + where + ": " + name + " must have one value per row (" + String(rows) + ")")
    var idp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=idb.addr)
    ids.append(idp[0])
    var chunk = _PD_ROW_CHUNK
    var tasks = (rows - 1 + chunk - 1) // chunk if rows > 1 else 0
    var task_counts = List[Int](length=max(tasks, 1), fill=0)
    var tcp = task_counts.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def count_changes(task: Int) {imm idp, imm tcp, imm rows, imm chunk}:
        var c = 0
        for r in range(1 + task * chunk, min(rows, 1 + (task + 1) * chunk)):  # the task's rows
            if idp[r] != idp[r - 1]:
                c += 1
        tcp[task] = c

    host_parallelize(count_changes, tasks)
    var total = 0
    for t in range(tasks):  # driver-loop: over the tasks' counts (one per chunk of rows), exclusive prefix
        var c = task_counts[t]
        task_counts[t] = total
        total += c
    offsets.resize(1 + total, Int32(0))
    ids.resize(1 + total, Int64(0))
    var op = offsets.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ip = ids.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def place_changes(task: Int) {imm idp, imm tcp, imm op, imm ip, imm rows, imm chunk}:
        var at = 1 + tcp[task]
        for r in range(1 + task * chunk, min(rows, 1 + (task + 1) * chunk)):  # the task's rows
            if idp[r] != idp[r - 1]:
                op[at] = Int32(r)
                ip[at] = idp[r]
                at += 1

    host_parallelize(place_changes, tasks)
    _ = len(task_counts)  # read by every task above
    _ = len(offsets)  # written by every task above
    _ = len(ids)
    _ = idb^
    offsets.append(Int32(rows))
    return PdGroups(offsets^, ids^)


def pd_per_unit(source: PythonObject, units: Int, name: String, where: String, fill: Float32, b: PythonObject,
                context: PythonObject) raises -> List[Float32]:
    """One float32 value per unit: None (every unit `fill`), a number (every unit), or a 1-D array of one value per
    unit."""
    if source is None:
        return List[Float32](length=units, fill=fill)
    if py_type(source) is b.float or py_type(source) is b.int:
        return List[Float32](length=units, fill=Float32(_float(source, b)))
    var dst = List[Float32](length=units, fill=Float32(0))
    var buf = admit_typed(source, "<f4", -1, name, context)
    if len(buf.shape) != 1 or buf.shape[0] != units:
        raise Error("ValueError: " + where + ": " + name + " must be a number or a 1-D array with one value per "
                    + "subject (" + String(units) + ")")
    unsafe_memcpy(dest=dst.unsafe_ptr(), src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=buf.addr),
                  count=units)
    _ = buf^
    return dst^


def _pack_rows(table: List[Float32], words: Int, units: Int, names: List[String], mut result: PythonObject,
               context: PythonObject) raises:
    """Row w of the (words x units) table as result[names[w]], one float32 array each."""
    var base = Int(table.unsafe_ptr())
    for w in range(words):  # driver-loop: over the result columns (one array each)
        var arr = admitted_unfilled([units], "<f4", context)
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=arr.addr),
                      src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=base + 4 * w * units),
                      count=units)
        py_setitem(result, PythonObject(names[w]), arr.keep)
    _ = len(table)


def _ids_array(ids: List[Int64], context: PythonObject) raises -> PythonObject:
    var arr = admitted_unfilled([len(ids)], "<i8", context)
    unsafe_memcpy(dest=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=arr.addr), src=ids.unsafe_ptr(),
                  count=len(ids))
    return arr.keep


# ---------------------------------------------------------------- nca
def _nca_names() -> List[String]:
    """The result columns in the order of pharmadev/codes.mojo PD_NCA_* (PKNCA's names, '.' written '_')."""
    var n: List[String] = [
        "cmax", "tmax", "tlast", "clast_obs", "auclast", "aumclast", "lambda_z", "r_squared", "adj_r_squared",
        "lambda_z_intercept", "lambda_z_time_first", "span_ratio", "half_life", "clast_pred", "aucinf_obs",
        "aucinf_pred", "aucpext_obs", "aucpext_pred", "aumcinf_obs", "aumcinf_pred", "mrt_obs", "cl_obs", "vz_obs",
        "vss_obs",
    ]
    return n^


def _pd_nca(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: conc, time, subject, dose, route, duration, auc_method, min_hl_points, adj_r_squared_factor,
    allow_tmax_in_half_life, first_tmax, numeric_mode, device."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var where = String("nca")
    var conc = admit_typed(args[0], "<f4", -1, "conc", context)
    if len(conc.shape) != 1:
        raise Error("ValueError: nca: conc must be a 1-D array of concentrations")
    var rows = conc.shape[0]
    var time = _column(args[1], rows, "time", where, context)
    var groups = pd_groups(args[2], rows, "subject", where, context)
    var s = len(groups.ids)
    var dose = pd_per_unit(args[3], s, "dose", where, _nan32(), b, context)
    var route_name = _str(args[4], "route", where, b)
    var route: Int
    if route_name == "extravascular":
        route = PD_ROUTE_EXTRAVASCULAR
    elif route_name == "intravascular":
        route = PD_ROUTE_INTRAVASCULAR
    else:
        raise Error("ValueError: nca: route must be 'extravascular' or 'intravascular'")
    var duration = pd_per_unit(args[5], s, "duration", where, Float32(0), b, context)
    var method_name = _str(args[6], "auc_method", where, b)
    var method: Int
    if method_name == "lin up/log down":
        method = PD_AUC_LINUP_LOGDOWN
    elif method_name == "linear":
        method = PD_AUC_LINEAR
    elif method_name == "lin-log":
        method = PD_AUC_LINLOG
    else:
        raise Error("ValueError: nca: auc_method must be 'lin up/log down', 'linear' or 'lin-log'")
    var min_points = _int(args[7], b)
    if min_points < 3:
        raise Error("ValueError: nca: min_hl_points must be at least 3")
    var factor = _float(args[8], b)
    if not (factor >= 0.0) or factor - factor != 0.0:
        raise Error("ValueError: nca: adj_r_squared_factor must be a finite non-negative number")
    var allow_tmax = _bool(args[9], b)
    var first_tmax = _bool(args[10], b)
    var table = List[Float32](length=PD_NCA_WORDS * s, fill=Float32(0))
    var ints = List[Int32](length=PD_NCA_INTS * s, fill=Int32(0))
    var request = PdNcaRequest(time.addr, conc.addr, Int(groups.offsets.unsafe_ptr()), Int(dose.unsafe_ptr()),
                               Int(duration.unsafe_ptr()), Int(table.unsafe_ptr()), Int(ints.unsafe_ptr()), s, rows,
                               method, route, min_points, 1 if allow_tmax else 0, 1 if first_tmax else 0, factor)
    var connection = _connection(args[11], args[12], where, context, b)
    # RUN
    var failed = -1
    with GILReleased(Python()):
        failed = connection.driver.nca(request)
    _ = conc^
    _ = time^
    _ = dose^
    _ = duration^
    # PACK
    mods.released()
    if failed >= 0:
        var code = Int(ints[failed * PD_NCA_INTS])
        var row = Int(ints[failed * PD_NCA_INTS + 1])
        var why = String("a negative or infinite concentration")
        if code == PD_ERR_TIME:
            why = "a time that is not finite or does not increase strictly within the subject"
        raise Error("ValueError: nca: subject " + String(failed) + " (ID " + String(groups.ids[failed]) + "), row "
                    + String(row) + ": " + why)
    var result = Python.dict()
    _pack_rows(table, PD_NCA_WORDS, s, _nca_names(), result, context)
    var npts = admitted_unfilled([s], "<i4", context)
    var npa = npts.addr
    var inp = ints.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var per = _PD_SUBJECTS_PER_TASK

    def pack_points(task: Int) {imm npa, imm inp, imm s, imm per}:
        var np_ptr = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=npa)
        for i in range(task * per, min(s, (task + 1) * per)):  # the task's subjects
            np_ptr[i] = inp[i * PD_NCA_INTS + 1]

    host_parallelize(pack_points, (s + per - 1) // per)
    py_setitem(result, "lambda_z_n_points", npts.keep)
    py_setitem(result, "subject", _ids_array(groups.ids, context))
    _ = table^
    _ = ints^
    _ = groups^
    return result


# ---------------------------------------------------------------- bioequivalence
def _be_names() -> List[String]:
    """The float64 result columns in the order of pharmadev/be_bodies.mojo PD_BE_* (the last, bioequivalent, is
    packed as uint8)."""
    var n: List[String] = [
        "point_estimate", "ci_lower", "ci_upper", "p_lower", "p_upper", "p_value", "log_difference", "se", "df",
        "mse", "cv",
    ]
    return n^


def _pd_bioequivalence(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: test, reference, sequence, design, alpha, theta1, theta2, device."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var where = String("bioequivalence")
    var device: FunctionDevice
    if args[7] is None:
        device = function_device_default()
    else:
        # the analysis is a host float64 step: CPU only (a GPU request is refused in words naming device='cpu')
        device = function_device_admit(args[7], where, False, True, context, b)
    _ = device
    var design_name = _str(args[3], "design", where, b)
    var design: Int
    if design_name == "2x2":
        design = PD_BE_2X2
    elif design_name == "paired":
        design = PD_BE_PAIRED
    elif design_name == "parallel":
        design = PD_BE_PARALLEL
    else:
        raise Error("ValueError: bioequivalence: design must be '2x2', 'paired' or 'parallel'")
    var test = admit_typed(args[0], "<f8", -1, "test", context)
    var reference = admit_typed(args[1], "<f8", -1, "reference", context)
    var nd = len(test.shape)
    if nd != len(reference.shape) or nd < 1 or nd > 2:
        raise Error("ValueError: bioequivalence: test and reference must both be 1-D (one metric) or both 2-D "
                    + "(subjects, metrics)")
    var n_t = test.shape[0]
    var n_r = reference.shape[0]
    var metrics = 1 if nd == 1 else test.shape[1]
    if nd == 2 and reference.shape[1] != metrics:
        raise Error("ValueError: bioequivalence: test and reference must have the same number of metrics")
    if design != PD_BE_PARALLEL and n_t != n_r:
        raise Error("ValueError: bioequivalence: design '" + design_name + "' pairs every test value with the same "
                    + "subject's reference value; test and reference must have the same number of rows")
    var seq_addr = 0
    var seq = AdmittedBuf(PythonObject(None), 0, List[Int]())
    if design == PD_BE_2X2:
        if args[2] is None:
            raise Error("ValueError: bioequivalence: design '2x2' requires sequence (0 = TR, test first; 1 = RT)")
        seq = admit_typed(args[2], "<i4", 1, "sequence", context)
        if seq.shape[0] != n_t:
            raise Error("ValueError: bioequivalence: sequence must have one value per subject (" + String(n_t) + ")")
        seq_addr = seq.addr
    elif args[2] is not None:
        raise Error("ValueError: bioequivalence: sequence belongs to design '2x2'")
    var alpha = _float(args[4], b)
    if not (alpha > 0.0 and alpha < 0.5):
        raise Error("ValueError: bioequivalence: alpha must be in (0, 0.5)")
    var theta1 = _float(args[5], b)
    if not (theta1 > 0.0 and theta1 < 1.0):
        raise Error("ValueError: bioequivalence: theta1 must be in (0, 1)")
    var theta2 = 1.0 / theta1 if args[6] is None else _float(args[6], b)
    if not (theta2 > 1.0) or theta2 - theta2 != 0.0:
        raise Error("ValueError: bioequivalence: theta2 must be a finite number above 1")
    var table = List[Float64](length=PD_BE_WORDS * metrics, fill=0.0)
    var err = List[Int32](length=2 * metrics, fill=Int32(0))
    var test_addr = test.addr
    var ref_addr = reference.addr
    var dst_addr = Int(table.unsafe_ptr())
    var err_addr = Int(err.unsafe_ptr())
    # RUN
    with GILReleased(Python()):
        pd_be_run(design, test_addr, n_t, ref_addr, n_r, seq_addr, metrics, alpha, theta1, theta2, dst_addr, err_addr)
    _ = test^
    _ = reference^
    _ = seq^
    # PACK
    mods.released()
    for j in range(metrics):  # small-loop(metrics: the first refused metric is raised)
        var code = Int(err[2 * j])
        if code != 0:
            var row = Int(err[2 * j + 1])
            if code == PD_BE_ERR_VALUE:
                var which = String("test") if row < n_t else String("reference")
                var at = row if row < n_t else row - n_t
                raise Error("ValueError: bioequivalence: " + which + " row " + String(at) + ", metric " + String(j)
                            + ": every value must be positive and finite (it is analysed on the log scale)")
            if code == PD_BE_ERR_SEQUENCE:
                raise Error("ValueError: bioequivalence: sequence row " + String(row) + " must be 0 (TR) or 1 (RT)")
            raise Error("ValueError: bioequivalence: too few subjects for design '" + design_name
                        + "' (a 2x2 crossover needs both sequences and at least 3 subjects)")
    var result = Python.dict()
    var names = _be_names()
    var base = Int(table.unsafe_ptr())
    for w in range(PD_BE_EQUIV):  # driver-loop: over the float64 result columns (one array each)
        var arr = admitted_unfilled([metrics], "<f8", context)
        unsafe_memcpy(dest=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=arr.addr),
                      src=MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=base + 8 * w * metrics),
                      count=metrics)
        py_setitem(result, PythonObject(names[w]), arr.keep)
    var eq = admitted_unfilled([metrics], "<u1", context)
    var eqp = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=eq.addr)
    for j in range(metrics):  # small-loop(metrics: one flag each)
        eqp[j] = UInt8(1) if table[PD_BE_EQUIV * metrics + j] == 1.0 else UInt8(0)
    py_setitem(result, "bioequivalent", eq.keep)
    _ = table^
    _ = err^
    return result


# ---------------------------------------------------------------- drm
def pd_unit_rows(source: PythonObject, units: Int, width: Int, name: String, where: String,
                 context: PythonObject) raises -> List[Float32]:
    """A row of `width` float32 words per unit from a (width,) array (every unit) or a (units, width) array."""
    var buf = admit_typed(source, "<f4", -1, name, context)
    var shared = len(buf.shape) == 1 and buf.shape[0] == width
    var each = len(buf.shape) == 2 and buf.shape[0] == units and buf.shape[1] == width
    if not shared and not each:
        raise Error("ValueError: " + where + ": " + name + " must have shape (" + String(width) + ",) or ("
                    + String(units) + ", " + String(width) + ")")
    var dst = List[Float32](length=units * width, fill=Float32(0))
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=buf.addr)
    if each:
        unsafe_memcpy(dest=dst.unsafe_ptr(), src=src, count=units * width)
    else:
        var dp = dst.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var per = _PD_SUBJECTS_PER_TASK
        var addr = buf.addr

        def copy_rows(task: Int) {imm dp, imm addr, imm units, imm per, imm width}:
            var sp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr)
            for i in range(task * per, min(units, (task + 1) * per)):  # the task's units
                for k in range(width):  # small-loop(the row's words: a model-sized width)
                    dp[i * width + k] = sp[k]

        host_parallelize(copy_rows, (units + per - 1) // per)
        _ = len(dst)  # written by every task above
    _ = buf^
    return dst^


def _pd_drm(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: dose, response, curveid, fct, weights, start, max_it, rel_tol, numeric_mode, device."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var where = String("drm")
    var dose = admit_typed(args[0], "<f4", -1, "dose", context)
    if len(dose.shape) != 1:
        raise Error("ValueError: drm: dose must be a 1-D array")
    var rows = dose.shape[0]
    var resp = _column(args[1], rows, "response", where, context)
    var groups = pd_groups(args[2], rows, "curveid", where, context)
    var curves = len(groups.ids)
    var fct = _str(args[3], "fct", where, b)
    var model: Int
    var p: Int
    if fct == "LL.4":
        model = PD_DRC_LL4
        p = 4
    elif fct == "LL.5":
        model = PD_DRC_LL5
        p = 5
    elif fct == "emax":
        model = PD_DRC_EMAX
        p = 3
    elif fct == "sigEmax":
        model = PD_DRC_SIGEMAX
        p = 4
    else:
        raise Error("ValueError: drm: fct must be 'LL.4', 'LL.5', 'emax' or 'sigEmax'")
    var has_w = args[4] is not None
    var w = AdmittedBuf(PythonObject(None), 0, List[Int]())
    if has_w:
        w = _column(args[4], rows, "weights", where, context)
    var has_start = args[5] is not None
    var start = List[Float32]()
    if has_start:
        start = pd_unit_rows(args[5], curves, p, "start", where, context)
    var max_it = _int(args[6], b)
    if max_it < 1:
        raise Error("ValueError: drm: max_it must be at least 1")
    var rel_tol = _float(args[7], b)
    if not (rel_tol > 0.0) or rel_tol - rel_tol != 0.0:
        raise Error("ValueError: drm: rel_tol must be a finite positive number")
    var params = List[Float32](length=curves * p, fill=Float32(0))
    var se = List[Float32](length=curves * p, fill=Float32(0))
    var stats = List[Float32](length=PD_DRC_STATS * curves, fill=Float32(0))
    var ints = List[Int32](length=PD_DRC_INTS * curves, fill=Int32(0))
    var request = PdDrcRequest(dose.addr, resp.addr, w.addr, Int(groups.offsets.unsafe_ptr()),
                               Int(start.unsafe_ptr()) if has_start else 0, Int(params.unsafe_ptr()),
                               Int(se.unsafe_ptr()), Int(stats.unsafe_ptr()), Int(ints.unsafe_ptr()), model, curves,
                               rows, p, max_it, 1 if has_w else 0, 1 if has_start else 0, rel_tol)
    var connection = _connection(args[8], args[9], where, context, b)
    # RUN
    var failed = -1
    with GILReleased(Python()):
        failed = connection.driver.drc(request)
    _ = dose^
    _ = resp^
    _ = w^
    _ = start^
    # PACK
    mods.released()
    if failed >= 0:
        var row = Int(ints[failed * PD_DRC_INTS + 1])
        raise Error("ValueError: drm: curve " + String(failed) + " (ID " + String(groups.ids[failed]) + "), row "
                    + String(row) + ": every dose must be finite and non-negative, every response finite and every "
                    + "weight positive")
    var result = Python.dict()
    var coef = admitted_unfilled([curves, p], "<f4", context)
    unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=coef.addr), src=params.unsafe_ptr(),
                  count=curves * p)
    py_setitem(result, "coefficients", coef.keep)
    var sea = admitted_unfilled([curves, p], "<f4", context)
    unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=sea.addr), src=se.unsafe_ptr(),
                  count=curves * p)
    py_setitem(result, "standard_errors", sea.keep)
    var rss = admitted_unfilled([curves], "<f4", context)
    var sigma = admitted_unfilled([curves], "<f4", context)
    var status = admitted_unfilled([curves], "<i4", context)
    var n_iter = admitted_unfilled([curves], "<i4", context)
    var df = admitted_unfilled([curves], "<i4", context)
    var converged = admitted_unfilled([curves], "<u1", context)
    var ra = rss.addr
    var sa = sigma.addr
    var sta = status.addr
    var ita = n_iter.addr
    var dfa = df.addr
    var cva = converged.addr
    var stp = stats.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var inp = ints.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var per = _PD_SUBJECTS_PER_TASK

    def pack_curves(task: Int) {imm ra, imm sa, imm sta, imm ita, imm dfa, imm cva, imm stp, imm inp, imm curves,
                                imm per}:
        var rp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=ra)
        var sp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=sa)
        var cp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=sta)
        var ip = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=ita)
        var dp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dfa)
        var vp = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=cva)
        for c in range(task * per, min(curves, (task + 1) * per)):  # the task's curves
            rp[c] = stp[c * PD_DRC_STATS]
            sp[c] = stp[c * PD_DRC_STATS + 1]
            var code = inp[c * PD_DRC_INTS]
            cp[c] = code
            ip[c] = inp[c * PD_DRC_INTS + 1]
            dp[c] = inp[c * PD_DRC_INTS + 2]
            vp[c] = UInt8(1) if (Int(code) == PD_FIT_CONVERGED or Int(code) == PD_FIT_STATIONARY) else UInt8(0)

    host_parallelize(pack_curves, (curves + per - 1) // per)
    _ = len(stats)  # read by every task above
    _ = len(ints)
    py_setitem(result, "rss", rss.keep)
    py_setitem(result, "sigma", sigma.keep)
    py_setitem(result, "status", status.keep)
    py_setitem(result, "n_iter", n_iter.keep)
    py_setitem(result, "df", df.keep)
    py_setitem(result, "converged", converged.keep)
    py_setitem(result, "curveid", _ids_array(groups.ids, context))
    _ = params^
    _ = se^
    _ = stats^
    _ = ints^
    _ = groups^
    return result


def pharmadev_operation(leaf: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """One drug-development call by its PD_OPN_* word (bindings/pharmadev_operation_names.mojo)."""
    classical_connect_numpy(context)
    if leaf == PD_OPN_NCA:
        return _pd_nca(args, context)
    if leaf == PD_OPN_BIOEQUIVALENCE:
        return _pd_bioequivalence(args, context)
    return _pd_drm(args, context)
