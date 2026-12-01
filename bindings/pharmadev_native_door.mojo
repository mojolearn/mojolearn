# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of `mojolearn.pharmadev`: `nca`, `bioequivalence`, `drm` and `pbpk_simulate` (lane nf-pharmadev,
2026-12-01), reached from the family's entry `x_pharmadev_call` (bindings/pharmadev_family_door.mojo,
`_mojolearn_pharmadev_host`; codes bindings/pharmadev_operation_names.mojo).

UNPACK: every argument admitted and refused by name here (shapes, names, ranges), the binding chosen once from
`numeric_mode` and `device` (`estimator_binding_device`), the subjects found from their IDs (one parallel pass;
NONMEM's rule: a new subject wherever the ID changes), per-subject values broadcast. RUN: pharmadev/pharmadev_api.mojo
`PdDriver` on the binding's `pharmadev_native_api_v1` table, the GIL released (one launch on a GPU image, every host
core on the CPU image), `bioequivalence` included (one thread per metric on a GPU image, one host task per metric on
the CPU image, the same body pharmadev/be_bodies.mojo; lane cov-nf-c-gpu-bayesbe, 2026-12-01). PACK: one array per
result column in a dict, or the refusal of the first refused unit by name."""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.memory import unsafe_memcpy, bitcast
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_setitem
from bindings.admitted_input_unpack import AdmittedBuf, admit_typed, admitted_unfilled, admitted_zeros
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.pharmadev_operation_names import PD_OPN_NCA, PD_OPN_BIOEQUIVALENCE, PD_OPN_DRM, PD_OPN_PBPK_SIMULATE
from providers.python.estimator_binding_pyapi_door import estimator_binding_device
from providers.python.function_device_boundary_door import function_device_admit
from core.function_device import FunctionDevice, function_device_default
from core.host_parallel import host_parallelize
from providers.python.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_entry, neural_descriptor_connect_factory_once,
)
from pharmadev.pharmadev_api import PD_ABI, PD_COUNT, PdDriver, PdNcaRequest, PdDrcRequest, PdPbpkRequest, PdBeRequest
# Only the leaves of codes and of be_bodies: the bodies stay out of the door's closure (every RUN, bioequivalence
# included, is the selected binding's table).
from pharmadev.codes import (
    PD_AUC_LINEAR, PD_AUC_LINUP_LOGDOWN, PD_AUC_LINLOG, PD_ROUTE_EXTRAVASCULAR, PD_ROUTE_INTRAVASCULAR, PD_NCA_WORDS,
    PD_NCA_INTS, PD_ERR_TIME, PD_ERR_CONC, PD_DRC_LL4, PD_DRC_LL5, PD_DRC_EMAX, PD_DRC_SIGEMAX, PD_DRC_STATS,
    PD_DRC_INTS, PD_FIT_CONVERGED, PD_FIT_STATIONARY, PB_N, PB_CONC, PB_PHYS, PB_V0, PB_NV, PB_Q0, PB_NQ, PB_KP0,
    PB_NKP, PB_BP, PB_FU, PB_CLINT, PB_CLR, PB_KA, PB_VMAX, PB_KM, PB_LUMEN, PB_LIVER,
)
from pharmadev.pbpk_defaults import pb_default_volume, pb_default_flow
from pkpd.codes import (
    PK_METHOD_EXPM, PK_METHOD_RK45, PK_METHOD_BDF, PK_STAT_WORDS, PK_REC_F, PK_REC_I, PK_TERM_MM, PK_TERM_WORDS,
    PK_TERMS_MAX, PK_ERR_RECORD, PK_ERR_RATE, PK_ERR_MAX_STEPS, PK_ERR_TOO_SMALL, PK_ERR_NONFINITE, PK_ERR_SS,
    PK_ERR_QUEUE, PK_ERR_SINGULAR, PK_ERR_SS2_LAG, PK_ERR_PARAMS,
)
from pharmadev.be_bodies import (
    PD_BE_2X2, PD_BE_PAIRED, PD_BE_PARALLEL, PD_BE_WORDS, PD_BE_EQUIV, PD_BE_ERR_VALUE, PD_BE_ERR_SEQUENCE,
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
    var buf = admit_typed(source, "<f4", -1, name, context)
    if len(buf.shape) == 0:  # a NumPy scalar or 0-d array: one value for every unit
        return List[Float32](length=units, fill=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=buf.addr)[0])
    var dst = List[Float32](length=units, fill=Float32(0))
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
    var request = PdBeRequest(test.addr, reference.addr, seq_addr, Int(table.unsafe_ptr()), Int(err.unsafe_ptr()),
                              design, n_t, n_r, metrics, alpha, theta1, theta2)
    # the binding of this call: None runs on this installation's device, "gpu" / "cpu" as asked (the table's
    # numeric mode is the installation's default: bioequivalence takes no numeric_mode)
    var connection = _connection(PythonObject(None), args[7], where, context, b)
    # RUN
    with GILReleased(Python()):
        _ = connection.driver.be(request)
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


# ---------------------------------------------------------------- pbpk_simulate
comptime _FILL = 0      # every word the given fill
comptime _VOLUMES = 1   # the reference volumes (pharmadev/pbpk_defaults.mojo)
comptime _FLOWS = 2     # the reference flows


def _pd_fill_rows(source: PythonObject, s: Int, width: Int, name: String, where: String, mut dst: List[Float32],
                  stride: Int, at: Int, fill: Float32, kind: Int, b: PythonObject, context: PythonObject) raises:
    """Every subject's `width` words at dst[subject * stride + at ..] from None (the default of `kind`), a number
    (every word), a (width,) array (every subject) or a (subjects, width) array (for width 1 also (subjects,))."""
    var mode = 0            # 0 the default, 1 a number, 2 one row for every subject, 3 a row per subject
    var value = fill
    var keep = AdmittedBuf(PythonObject(None), 0, List[Int]())
    if source is None:
        mode = 0
    elif py_type(source) is b.float or py_type(source) is b.int:
        mode = 1
        value = Float32(_float(source, b))
    else:
        keep = admit_typed(source, "<f4", -1, name, context)
        var nd = len(keep.shape)
        if nd == 0:  # a NumPy scalar or 0-d array: every word
            mode = 1
            value = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=keep.addr)[0]
        elif nd == 1 and keep.shape[0] == width and (width != 1 or s == 1):
            mode = 2
        elif (nd == 2 and keep.shape[0] == s and keep.shape[1] == width) or (width == 1 and nd == 1
                                                                            and keep.shape[0] == s):
            mode = 3
        else:
            raise Error("ValueError: " + where + ": " + name + " must be a number, or have shape (" + String(width)
                        + ",) or (" + String(s) + ", " + String(width) + ")")
    var src = keep.addr
    var dp = dst.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var per = _PD_SUBJECTS_PER_TASK

    def rows(task: Int) {imm dp, imm src, imm mode, imm value, imm kind, imm s, imm per, imm width, imm stride,
                         imm at}:
        var sp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src)
        for i in range(task * per, min(s, (task + 1) * per)):  # the task's subjects
            for k in range(width):  # small-loop(the row's words: a model-sized width)
                var v = value
                if mode == 0:
                    if kind == _VOLUMES:
                        v = pb_default_volume(k)
                    elif kind == _FLOWS:
                        v = pb_default_flow(k)
                elif mode == 2:
                    v = sp[k]
                elif mode == 3:
                    v = sp[i * width + k]
                dp[i * stride + at + k] = v

    host_parallelize(rows, (s + per - 1) // per)
    _ = len(dst)  # written by every task above
    _ = keep^     # read by every task above


@fieldwise_init
struct PdRecords(Movable):
    """The engine's record words (pkpd/engine.mojo): float32 TIME, AMT, RATE, II and int32 EVID, CMT, SS, ADDL."""
    var rf: List[Float32]
    var ri: List[Int32]


def _pd_records(args: PythonObject, rows: Int, time_addr: Int, where: String,
                context: PythonObject) raises -> PdRecords:
    """args[1], args[3] .. args[8]: amt, evid, cmt, rate, ii, ss, addl (each None or one value per row), packed in ONE
    parallel pass over the rows. An absent column is 0; an absent EVID is NONMEM's convention (a row with an amount
    is a dose)."""
    var rf = List[Float32](length=rows * PK_REC_F, fill=Float32(0))
    var ri = List[Int32](length=rows * PK_REC_I, fill=Int32(0))
    var amt = _column_opt(args[1], rows, "amt", where, context)
    var rate = _column_opt(args[5], rows, "rate", where, context)
    var ii = _column_opt(args[6], rows, "ii", where, context)
    var evid = _icolumn(args[3], rows, "evid", where, context)
    var cmt = _icolumn(args[4], rows, "cmt", where, context)
    var ss = _icolumn(args[7], rows, "ss", where, context)
    var addl = _icolumn(args[8], rows, "addl", where, context)
    var rfp = rf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var rip = ri.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var a_time = time_addr
    var a_amt = amt.addr
    var a_rate = rate.addr
    var a_ii = ii.addr
    var a_evid = evid.addr
    var a_cmt = cmt.addr
    var a_ss = ss.addr
    var a_addl = addl.addr
    var chunk = _PD_ROW_CHUNK

    def pack(task: Int) {imm rfp, imm rip, imm a_time, imm a_amt, imm a_rate, imm a_ii, imm a_evid, imm a_cmt,
                         imm a_ss, imm a_addl, imm rows, imm chunk}:
        var fp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a_time)
        for r in range(task * chunk, min(rows, (task + 1) * chunk)):  # the task's rows
            rfp[r * PK_REC_F] = fp[r]
            var dose = Float32(0)
            if a_amt != 0:
                dose = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a_amt)[r]
                rfp[r * PK_REC_F + 1] = dose
            if a_rate != 0:
                rfp[r * PK_REC_F + 2] = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a_rate)[r]
            if a_ii != 0:
                rfp[r * PK_REC_F + 3] = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a_ii)[r]
            if a_evid != 0:
                rip[r * PK_REC_I] = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a_evid)[r]
            else:
                rip[r * PK_REC_I] = Int32(1) if dose != Float32(0) else Int32(0)
            if a_cmt != 0:
                rip[r * PK_REC_I + 1] = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a_cmt)[r]
            if a_ss != 0:
                rip[r * PK_REC_I + 2] = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a_ss)[r]
            if a_addl != 0:
                rip[r * PK_REC_I + 3] = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a_addl)[r]

    host_parallelize(pack, (rows + chunk - 1) // chunk)
    _ = len(rf)  # written by every task above
    _ = len(ri)
    _ = amt^  # read by every task above
    _ = rate^
    _ = ii^
    _ = evid^
    _ = cmt^
    _ = ss^
    _ = addl^
    return PdRecords(rf^, ri^)


def _column_opt(source: PythonObject, rows: Int, name: String, where: String,
                context: PythonObject) raises -> AdmittedBuf:
    """`_column`, or an empty buffer (address 0) for None."""
    if source is None:
        return AdmittedBuf(PythonObject(None), 0, List[Int]())
    return _column(source, rows, name, where, context)


def _icolumn(source: PythonObject, rows: Int, name: String, where: String, context: PythonObject) raises -> AdmittedBuf:
    """An int32 column of one value per row, or an empty buffer (address 0) for None."""
    if source is None:
        return AdmittedBuf(PythonObject(None), 0, List[Int]())
    var buf = admit_typed(source, "<i4", -1, name, context)
    if len(buf.shape) != 1 or buf.shape[0] != rows:
        raise Error("ValueError: " + where + ": " + name + " must be a 1-D array with one value per row ("
                    + String(rows) + ")")
    return buf^


def _pbpk_status_text(code: Int) -> String:
    if code == PK_ERR_RECORD:
        return "a malformed record (times must not decrease within a subject; EVID 0-4; CMT 0..15; SS 0-2; ADDL >= 0; II > 0 with SS or ADDL)"
    if code == PK_ERR_RATE:
        return "an infusion whose RATE is not 0 or positive"
    if code == PK_ERR_MAX_STEPS:
        return "more than max_steps integration steps"
    if code == PK_ERR_TOO_SMALL:
        return "a step size below the smallest representable step"
    if code == PK_ERR_NONFINITE:
        return "a non-finite state"
    if code == PK_ERR_SS:
        return "a steady state that did not converge in max_ss_iter dosing intervals"
    if code == PK_ERR_QUEUE:
        return "more than 32 running infusions or 32 pending dose series"
    if code == PK_ERR_SINGULAR:
        return "a singular linear system"
    if code == PK_ERR_SS2_LAG:
        return "SS=2 on a compartment with a lag time, which is not supported"
    if code == PK_ERR_PARAMS:
        return ("an invalid parameter (volumes, partition coefficients and the blood-to-plasma ratio must be positive, "
                + "flows, clearances, ka and Vmax non-negative, fraction_unbound in (0, 1], km positive; "
                + "bioavailability, lag and initial amounts finite and non-negative)")
    return "an integration failure"


def _pd_pbpk(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args: time, amt, id, evid, cmt, rate, ii, ss, addl, volumes, flows, partition_coefficients, blood_to_plasma,
    fraction_unbound, hepatic_clint, renal_clearance, ka, vmax, km, bioavailability, lag, initial, method, rtol, atol,
    max_step, first_step, dense_output, max_steps, ss_rtol, ss_atol, max_ss_iter, numeric_mode, device."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var where = String("pbpk_simulate")
    var time = admit_typed(args[0], "<f4", -1, "time", context)
    if len(time.shape) != 1:
        raise Error("ValueError: pbpk_simulate: time must be a 1-D array of record times")
    var rows = time.shape[0]
    var method = PK_METHOD_BDF
    var mname = _str(args[22], "method", where, b)
    if mname == "BDF":
        method = PK_METHOD_BDF
    elif mname == "RK45":
        method = PK_METHOD_RK45
    elif mname == "expm":
        method = PK_METHOD_EXPM
    else:
        raise Error("ValueError: pbpk_simulate: method must be 'BDF', 'RK45' or 'expm'")
    var saturable = args[17] is not None
    if saturable != (args[18] is not None):
        raise Error("ValueError: pbpk_simulate: vmax and km go together (the saturable hepatic term)")
    if saturable and method == PK_METHOD_EXPM:
        raise Error("ValueError: pbpk_simulate: the saturable hepatic term (vmax, km) needs method='BDF' or 'RK45'")
    var records = _pd_records(args, rows, time.addr, where, context)
    var groups = pd_groups(args[2], rows, "id", where, context)
    var s = len(groups.ids)
    # the physiology rows
    var phys = List[Float32](length=s * PB_PHYS, fill=Float32(0))
    _pd_fill_rows(args[9], s, PB_NV, "volumes", where, phys, PB_PHYS, PB_V0, Float32(0), _VOLUMES, b, context)
    _pd_fill_rows(args[10], s, PB_NQ, "flows", where, phys, PB_PHYS, PB_Q0, Float32(0), _FLOWS, b, context)
    _pd_fill_rows(args[11], s, PB_NKP, "partition_coefficients", where, phys, PB_PHYS, PB_KP0, Float32(1.0), _FILL,
                  b, context)
    _pd_fill_rows(args[12], s, 1, "blood_to_plasma", where, phys, PB_PHYS, PB_BP, Float32(1.0), _FILL, b, context)
    _pd_fill_rows(args[13], s, 1, "fraction_unbound", where, phys, PB_PHYS, PB_FU, Float32(1.0), _FILL, b, context)
    _pd_fill_rows(args[14], s, 1, "hepatic_clint", where, phys, PB_PHYS, PB_CLINT, Float32(0), _FILL, b, context)
    _pd_fill_rows(args[15], s, 1, "renal_clearance", where, phys, PB_PHYS, PB_CLR, Float32(0), _FILL, b, context)
    _pd_fill_rows(args[16], s, 1, "ka", where, phys, PB_PHYS, PB_KA, Float32(1.0), _FILL, b, context)
    _pd_fill_rows(args[17], s, 1, "vmax", where, phys, PB_PHYS, PB_VMAX, Float32(0), _FILL, b, context)
    _pd_fill_rows(args[18], s, 1, "km", where, phys, PB_PHYS, PB_KM, Float32(1.0), _FILL, b, context)
    # the dose modifiers (bioavailability and lag of the gut lumen; every other compartment F 1, no lag) and x0
    var dmod = List[Float32](length=s * 4 * PB_N, fill=Float32(0))
    var dp = dmod.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var per = _PD_SUBJECTS_PER_TASK

    def unit_f(task: Int) {imm dp, imm s, imm per}:
        for i in range(task * per, min(s, (task + 1) * per)):  # the task's subjects
            for c in range(PB_N):  # small-loop(compartments: F = 1)
                dp[i * 4 * PB_N + c] = Float32(1.0)

    host_parallelize(unit_f, (s + per - 1) // per)
    _ = len(dmod)  # written by every task above
    _pd_fill_rows(args[19], s, 1, "bioavailability", where, dmod, 4 * PB_N, PB_LUMEN, Float32(1.0), _FILL, b, context)
    _pd_fill_rows(args[20], s, 1, "lag", where, dmod, 4 * PB_N, PB_N + PB_LUMEN, Float32(0), _FILL, b, context)
    var x0 = List[Float32](length=s * PB_N, fill=Float32(0))
    _pd_fill_rows(args[21], s, PB_N, "initial", where, x0, PB_N, 0, Float32(0), _FILL, b, context)
    # the saturable term: one Michaelis-Menten term on the liver (pkpd/rhs_bodies.mojo PK_TERM_MM), its parameter
    # words right after the rate matrix (pharmadev/pbpk_bodies.mojo `pb_rate_matrix`)
    var spec = List[Int32](length=1 + PK_TERM_WORDS * PK_TERMS_MAX, fill=Int32(0))
    if saturable:
        spec[0] = Int32(1)
        spec[1] = Int32(PK_TERM_MM)
        spec[2] = Int32(PB_LIVER)
        spec[5] = Int32(0)
    # the solver options (pkpd simulate's)
    var rtol = _float(args[23], b)
    var atol = _float(args[24], b)
    var max_step = _float(args[25], b)
    var first_step = 0.0 if args[26] is None else _float(args[26], b)
    var dense = _bool(args[27], b)
    var max_steps = _int(args[28], b)
    var ss_rtol = _float(args[29], b)
    var ss_atol = _float(args[30], b)
    var max_ss_iter = _int(args[31], b)
    if not (rtol > 0.0) or not (atol >= 0.0):
        raise Error("ValueError: pbpk_simulate: rtol must be positive and atol non-negative")
    if not (max_step > 0.0):
        raise Error("ValueError: pbpk_simulate: max_step must be positive")
    if args[26] is not None and not (first_step > 0.0):
        raise Error("ValueError: pbpk_simulate: first_step must be positive")
    if max_steps < 1 or max_ss_iter < 1:
        raise Error("ValueError: pbpk_simulate: max_steps and max_ss_iter must be positive")
    if not (ss_rtol >= 0.0) or not (ss_atol >= 0.0) or not (ss_rtol > 0.0 or ss_atol > 0.0):
        raise Error("ValueError: pbpk_simulate: ss_rtol and ss_atol must be non-negative, one of them positive")
    var amounts = admitted_zeros([rows, PB_N], "<f4", context)
    var conc = admitted_zeros([rows, PB_CONC], "<f4", context)
    var stats = List[Int32](length=s * PK_STAT_WORDS, fill=Int32(0))
    var request = PdPbpkRequest(Int(records.rf.unsafe_ptr()), Int(records.ri.unsafe_ptr()),
                                Int(groups.offsets.unsafe_ptr()), Int(phys.unsafe_ptr()), Int(dmod.unsafe_ptr()),
                                Int(x0.unsafe_ptr()), Int(spec.unsafe_ptr()), amounts.addr, conc.addr,
                                Int(stats.unsafe_ptr()), method, s, rows, 1 if saturable else 0, 1 if dense else 0,
                                max_steps, max_ss_iter, rtol, atol, max_step, first_step, ss_rtol, ss_atol)
    var connection = _connection(args[32], args[33], where, context, b)
    # RUN
    var failed = -1
    with GILReleased(Python()):
        failed = connection.driver.pbpk(request)
    _ = time^
    _ = records^
    _ = phys^
    _ = dmod^
    _ = x0^
    _ = spec^
    # PACK
    mods.released()
    if failed >= 0:
        var code = Int(stats[failed * PK_STAT_WORDS])
        var row = Int(stats[failed * PK_STAT_WORDS + 1])
        raise Error("ValueError: pbpk_simulate: subject " + String(failed) + " (ID " + String(groups.ids[failed])
                    + "), record " + String(row) + ": " + _pbpk_status_text(code))
    var result = Python.dict()
    py_setitem(result, "amounts", amounts.keep)
    py_setitem(result, "concentrations", conc.keep)
    var names: List[String] = ["nfev", "njev", "nlu", "nsteps"]
    var counts = List[Int]()
    for w in range(4):  # driver-loop: over the four statistics arrays
        var arr = admitted_unfilled([s], "<i4", context)
        counts.append(arr.addr)
        py_setitem(result, PythonObject(names[w]), arr.keep)
    var cap = counts.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var stp = stats.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def pack_stats(task: Int) {imm cap, imm stp, imm s, imm per}:
        for i in range(task * per, min(s, (task + 1) * per)):  # the task's subjects
            for w in range(4):  # small-loop(statistics: nfev, njev, nlu, nsteps)
                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=cap[w])[i] = stp[i * PK_STAT_WORDS + 2 + w]

    host_parallelize(pack_stats, (s + per - 1) // per)
    _ = len(counts)  # read by every task above
    _ = len(stats)
    py_setitem(result, "subject", _ids_array(groups.ids, context))
    _ = groups^
    return result


def pharmadev_operation(leaf: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """One drug-development call by its PD_OPN_* word (bindings/pharmadev_operation_names.mojo)."""
    classical_connect_numpy(context)
    if leaf == PD_OPN_NCA:
        return _pd_nca(args, context)
    if leaf == PD_OPN_BIOEQUIVALENCE:
        return _pd_bioequivalence(args, context)
    if leaf == PD_OPN_DRM:
        return _pd_drm(args, context)
    return _pd_pbpk(args, context)
