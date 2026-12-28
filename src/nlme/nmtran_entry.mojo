# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FUNCTION ENTRY OF `pharmacometrics.read_nmtran` (lane N-NLME, pass 3, 2026-12-06; docs/plans/
C_LIBRARY_PASS3_SPEC.md 4.4 row "RUN the door sequences", 6 "NM-TRAN control streams", 7.1 row N-NLME): the NM-TRAN
control stream read WHOLE in core, with no Python: the door's UNPACK of the control stream (its text, or the path of
its file: bindings/nlme_nmtran_door.mojo `_nm_text`, moved here as `nmtran_text`), the parser (nlme/nmtran.mojo
`nmtran_parse`, already core), and the door's PACK of the specification (`_spec` / `_estimator_kwargs`), here as its
JSON text (`nmtran_spec_json`): exactly Python's `json.dumps(read_nmtran(control_stream))` (default separators,
ensure_ascii, tuples as arrays, None as null, a float as repr(float), the infinite THETA bounds as -Infinity /
Infinity), so `json.loads` of the C result equals Python's dict with its tuples as lists.

  nmtran_text(arg, base_dir)           the control stream's text: `arg` itself when it holds a newline or a '$', else
                                       the file it names (read here); `base_dir` the directory $DATA resolves against
  nmtran_spec_json(m)                  the specification's JSON text
  nmtran_entry_v1                      the descriptor entry (NMTRAN_ABI): operation 0 READ: address 0 the control
                                       stream argument's UTF-8 bytes, int 0 their count; address 1 the output buffer,
                                       int 1 its capacity; the result word the JSON's byte count

ONE BODY: the parse is nlme/nmtran.mojo's (the door calls it); `nmtran_text` and `nmtran_spec_json` are the door's
UNPACK and PACK as typed Mojo, which the Python pass switches the door to (its `_spec` dict is then `json.loads` of
this text, or the door keeps building the dict from the same fields: the Python pass decides) and deletes the copy.

Typed Mojo only. MODULE STATE: none. Cost: once per call, the parse (the door's) and one text of a few kilobytes;
serial by nature (one control stream).
"""
from std.collections.string import chr
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.host_ran import function_ran_on_cpu
from core.member_schema_text import schema_float_repr
from core.text_utf8 import text_admitted  # the text rule: a control stream file is made valid text where it enters
from nlme.nmtran import NmModel, nmtran_parse, nmtran_dirname, nm_dose_names

comptime NMTRAN_ABI = "mojolearn.pharmacometrics.nmtran.v1"
comptime NMTRAN_OPERATIONS = "0 read -;"
comptime NMTRAN_OPERATION_COUNT = 1
comptime NMTRAN_ADDRESSES = 2
comptime NMTRAN_INTS = 2
comptime NMTRAN_FLOATS = 0
comptime NMTRAN_OP_READ = 0


def nmtran_text(arg: String, mut base_dir: String) raises -> String:
    """The door's `_nm_text` (bindings/nlme_nmtran_door.mojo:33-58), moved: a str holding a newline or a '$' is the
    control stream's text (`base_dir` ""); any other str is the path of its file, read here (`base_dir` its
    directory)."""
    var b = arg.as_bytes()
    var is_text = False
    for i in range(len(b)):  # small-loop(the argument's bytes, once per call)
        if Int(b[i]) == 10 or Int(b[i]) == 36:
            is_text = True
            break
    if is_text:
        base_dir = String("")
        return arg
    var bytes = List[UInt8]()
    try:
        var f = open(arg, "r")
        bytes = f.read_bytes()
        f.close()
    except error:
        raise Error("ValueError: cannot read the control stream file '" + arg + "' (" + String(error) + "); a control "
                    "stream's text holds its '$' records")
    base_dir = nmtran_dirname(arg)
    # THE TEXT RULE (core/text_utf8.mojo), once, here: the model keeps this text and answers it (to_nmtran), and every
    # refusal of the parse quotes its line. A control stream is never refused for the encoding of a COMMENT (a
    # Latin-1 comment is common in old control streams, and nlme/nmtran.mojo `_split_lines` drops a comment that is
    # not ASCII): a byte that is not UTF-8 is replaced by U+FFFD, as in a control stream given as text (capi
    # `_c_text`), so the kept text is valid. Outside a comment every byte must be ASCII, by `_split_lines`' own
    # refusal naming the line ("a character outside ASCII outside a comment"), which a replaced byte also meets
    return text_admitted(bytes^)


# ---------------------------------------------------------------- JSON as Python's json.dumps writes it


def _hex4(code: Int) -> String:
    """`\\u` and four lower-case hex digits (json.dumps' escape)."""
    var js =String("\\u")
    var shift = 12
    while shift >= 0:  # small-loop(four hex digits)
        var d = (code >> shift) & 15
        js +=chr(d + 48) if d < 10 else chr(d - 10 + 97)
        shift -= 4
    return js^


def _json_str(s: String) -> String:
    """A str as json.dumps writes it (ensure_ascii: every code point above 0x7e escaped, \\uXXXX, a surrogate pair
    above 0xffff; the short escapes of '"', '\\', '\\n', '\\r', '\\t', '\\b', '\\f')."""
    var b = s.as_bytes()
    var js =String("\"")
    var i = 0
    var n = len(b)
    while i < n:  # small-loop(the bytes of one str of the specification)
        var c = Int(b[i])
        if c == 34:
            js +="\\\""
            i += 1
        elif c == 92:
            js +="\\\\"
            i += 1
        elif c == 10:
            js +="\\n"
            i += 1
        elif c == 13:
            js +="\\r"
            i += 1
        elif c == 9:
            js +="\\t"
            i += 1
        elif c == 8:
            js +="\\b"
            i += 1
        elif c == 12:
            js +="\\f"
            i += 1
        elif c < 32 or c == 127:
            js +=_hex4(c)
            i += 1
        elif c < 128:
            js +=chr(c)
            i += 1
        else:
            # one UTF-8 sequence -> its code point
            var cp = 0
            var extra = 0
            if c >= 240:
                cp = c & 7
                extra = 3
            elif c >= 224:
                cp = c & 15
                extra = 2
            else:
                cp = c & 31
                extra = 1
            for k in range(extra):  # small-loop(the continuation bytes of one code point)
                if i + 1 + k < n:
                    cp = (cp << 6) | (Int(b[i + 1 + k]) & 63)
            i += 1 + extra
            if cp > 0xFFFF:
                var v = cp - 0x10000
                js +=_hex4(0xD800 + (v >> 10))
                js +=_hex4(0xDC00 + (v & 1023))
            else:
                js +=_hex4(cp)
    js +="\""
    return js^


def _json_float(x: Float64) -> String:
    """A float as json.dumps writes it: repr(float), and NaN / Infinity / -Infinity (allow_nan)."""
    if x != x:
        return String("NaN")
    if x == Float64(1.0) / Float64(0.0):
        return String("Infinity")
    if x == Float64(-1.0) / Float64(0.0):
        return String("-Infinity")
    return schema_float_repr(x)


def _json_bool(v: Bool) -> String:
    return String("true") if v else String("false")


def _floats(values: List[Float64]) -> String:
    var js =String("[")
    for i in range(len(values)):  # small-loop(a model-size vector)
        if i > 0:
            js +=", "
        js +=_json_float(values[i])
    js +="]"
    return js^


def _strs(values: List[String]) -> String:
    var js =String("[")
    for i in range(len(values)):  # small-loop(a model-size list of names)
        if i > 0:
            js +=", "
        js +=_json_str(values[i])
    js +="]"
    return js^


def _bools(values: List[Bool]) -> String:
    var js =String("[")
    for i in range(len(values)):  # small-loop(a model-size vector)
        if i > 0:
            js +=", "
        js +=_json_bool(values[i])
    js +="]"
    return js^


def _key(mut js: String, first: Bool, key: String):
    # lane AUDIT-W2-CORE: `out` is a reserved word (an argument convention): the JSON text is `js` in this file
    if not first:
        js +=", "
    js +=_json_str(key)
    js +=": "


def _flags_object(flags: List[Bool]) -> String:
    """The door's `_flags_object`: null when no flag is set, else the list of bools."""
    var seen = False
    for i in range(len(flags)):  # small-loop(a model-size vector)
        if flags[i]:
            seen = True
    if not seen:
        return String("null")
    return _bools(flags)


def _bounds_object(has_lo: List[Bool], lo: List[Float64], has_hi: List[Bool], hi: List[Float64]) -> String:
    """The door's `_bounds_object`: null when no bound is set, else per parameter null or [lower or null, upper or
    null]."""
    var seen = False
    for i in range(len(has_lo)):  # small-loop(a model-size vector)
        if has_lo[i] or has_hi[i]:
            seen = True
    if not seen:
        return String("null")
    var js =String("[")
    for i in range(len(has_lo)):  # small-loop(a model-size vector)
        if i > 0:
            js +=", "
        if not has_lo[i] and not has_hi[i]:
            js +="null"
        else:
            js +="["
            js +=_json_float(lo[i]) if has_lo[i] else String("null")
            js +=", "
            js +=_json_float(hi[i]) if has_hi[i] else String("null")
            js +="]"
    js +="]"
    return js^


def _estimator_json(m: NmModel) -> String:
    """The door's `_estimator_kwargs` (bindings/nlme_nmtran_door.mojo:126-179), its keys in its order."""
    var js =String("{")
    _key(js,True, "model")
    js +=_json_str(m.model_word)
    _key(js,False, "parameterization")
    js +=_json_str(m.param_word)
    _key(js,False, "method")
    js +=_json_str(m.method_word)
    _key(js,False, "theta")
    js +=_floats(m.theta)
    _key(js,False, "omega")
    var q = len(m.eta_names)
    if not m.omega_full:
        js +=_floats(m.omega)
    else:
        js +="["
        for a in range(q):  # small-loop(OMEGA's rows)
            if a > 0:
                js +=", "
            js +="["
            for b in range(q):  # small-loop(OMEGA's columns)
                if b > 0:
                    js +=", "
                js +=_json_float(m.omega[a * q + b])
            js +="]"
        js +="]"
    _key(js,False, "sigma")
    js +=_floats(m.sigma)
    _key(js,False, "eta")
    js +=_strs(m.eta_names)
    _key(js,False, "eta_model")
    js +=_strs(m.eta_models)
    _key(js,False, "error")
    js +=_json_str(m.error_word)
    _key(js,False, "covariates")
    if len(m.cv_param) == 0:
        js +="null"
    else:
        js +="["
        for e in range(len(m.cv_param)):  # small-loop(the covariate effects, at most 8)
            if e > 0:
                js +=", "
            js +="[" + _json_str(m.cv_param[e]) + ", " + String(m.cv_col[e]) + ", " + _json_str(m.cv_kind[e]) + ", "
            js +=_json_float(m.cv_ref[e]) + ", " + _json_float(m.cv_init[e]) + "]"
        js +="]"
    _key(js,False, "theta_bounds")
    js +=_bounds_object(m.t_has_lo, m.t_lo, m.t_has_hi, m.t_hi)
    _key(js,False, "theta_fixed")
    js +=_flags_object(m.t_fixed)
    _key(js,False, "covariate_bounds")
    js +=_bounds_object(m.c_has_lo, m.c_lo, m.c_has_hi, m.c_hi)
    _key(js,False, "covariate_fixed")
    js +=_flags_object(m.c_fixed)
    _key(js,False, "omega_fixed")
    if m.om_block_fixed:
        js +="true"
    else:
        js +=_flags_object(m.om_fixed)
    _key(js,False, "sigma_fixed")
    js +=_flags_object(m.sg_fixed)
    _key(js,False, "dose_parameters")
    var dp = nm_dose_names(m)
    if len(dp) > 0:
        js +=_strs(dp)
    else:
        js +="null"
    _key(js,False, "covariance")
    js +=_json_bool(m.covariance)
    _key(js,False, "covariance_matrix")
    js +=_json_str(m.matrix_word)
    if m.has_max_iter:
        _key(js,False, "max_iter")
        js +=String(m.max_iter)
    if m.has_tol:
        _key(js,False, "tol")
        js +=_json_float(m.tol)
    if m.has_n_exploratory:
        _key(js,False, "n_exploratory")
        js +=String(m.n_exploratory)
    if m.has_n_smoothing:
        _key(js,False, "n_smoothing")
        js +=String(m.n_smoothing)
    if m.has_n_chains:
        _key(js,False, "n_chains")
        js +=String(m.n_chains)
    if m.has_seed:
        _key(js,False, "seed")
        js +=String(m.seed)
    if m.has_n_is:
        _key(js,False, "n_is_samples")
        js +=String(m.n_is)
    js +="}"
    return js^


def nmtran_spec_json(m: NmModel) -> String:
    """The door's `_spec` (bindings/nlme_nmtran_door.mojo:182-258) as json.dumps writes the dict (module note)."""
    var inf = Float64(1.0) / Float64(0.0)
    var js =String("{")
    _key(js,True, "problem")
    js +=_json_str(m.problem)
    _key(js,False, "advan")
    js +=String(m.advan)
    _key(js,False, "trans")
    js +=String(m.trans)
    _key(js,False, "model")
    js +=_json_str(m.model_word)
    _key(js,False, "estimator")
    js +=_estimator_json(m)
    _key(js,False, "parameters")
    js +=_strs(m.param_names)
    _key(js,False, "nonmem_parameters")
    js +=_strs(m.nm_param_names)
    # $INPUT and the positions of the reserved items in the data file (0-based, dropped columns counted); a name
    # given twice keeps its first place in the dict and its last position (Python's dict assignment)
    _key(js,False, "input")
    js +="["
    var pos_names = List[String]()
    var pos_values = List[Int]()
    for i in range(len(m.in_name)):  # small-loop($INPUT's columns)
        if i > 0:
            js +=", "
        js +="[" + _json_str(m.in_name[i]) + ", " + _json_str(m.in_alias[i]) + ", " + _json_bool(m.in_drop[i]) + "]"
        if not m.in_drop[i]:
            var found = -1
            for j in range(len(pos_names)):  # small-loop(the positions so far)
                if pos_names[j] == m.in_name[i]:
                    found = j
            if found >= 0:
                pos_values[found] = i
            else:
                pos_names.append(m.in_name[i])
                pos_values.append(i)
    js +="]"
    _key(js,False, "columns")
    js +="{"
    for j in range(len(pos_names)):  # small-loop(the positions)
        _key(js,j == 0, pos_names[j])
        js +=String(pos_values[j])
    js +="}"
    _key(js,False, "cov_columns")
    js +="["
    for i in range(len(m.cc_label)):  # small-loop(the COV columns)
        if i > 0:
            js +=", "
        js +="[" + _json_str(m.cc_label[i]) + ", " + _json_str(m.cc_source[i]) + ", "
        if m.cc_has_eq[i]:
            js +="[" + _json_str(m.cc_op[i]) + ", " + _json_float(m.cc_eq[i]) + "]"
        else:
            js +="null"
        js +="]"
    js +="]"
    _key(js,False, "data")
    js +="{"
    _key(js,True, "file")
    js +=_json_str(m.data_file)
    _key(js,False, "path")
    js +=_json_str(m.data_path)
    _key(js,False, "ignore")
    js +=_json_str(m.ignore_char)
    var ign = String("[")
    var acc = String("[")
    var n_ign = 0
    var n_acc = 0
    for i in range(len(m.dc_col)):  # small-loop($DATA's conditions)
        var c = "[" + _json_str(m.dc_col[i]) + ", " + _json_str(m.dc_op[i]) + ", " + _json_float(m.dc_val[i]) + "]"
        if m.dc_accept[i]:
            acc += (", " if n_acc > 0 else "") + c
            n_acc += 1
        else:
            ign += (", " if n_ign > 0 else "") + c
            n_ign += 1
    _key(js,False, "ignore_conditions")
    js +=ign + "]"
    _key(js,False, "accept_conditions")
    js +=acc + "]"
    js +="}"
    # THETA, in NONMEM's order
    var lo = List[Float64]()
    var hi = List[Float64]()
    for i in range(len(m.th_init)):  # small-loop(the THETAs)
        lo.append(m.th_lo[i] if m.th_has_lo[i] else -inf)
        hi.append(m.th_hi[i] if m.th_has_hi[i] else inf)
    _key(js,False, "theta_init")
    js +=_floats(m.th_init)
    _key(js,False, "theta_lower")
    js +=_floats(lo)
    _key(js,False, "theta_upper")
    js +=_floats(hi)
    _key(js,False, "theta_fix")
    js +=_bools(m.th_fix)
    _key(js,False, "theta_roles")
    js +="["
    for i in range(len(m.th_init)):  # small-loop(the THETAs)
        if i > 0:
            js +=", "
        js +=("[" + _json_str("THETA(" + String(i + 1) + ")") + ", " + _json_str(m.th_desc[i]) + ", "
                + _json_str(m.th_label[i]) + "]")
    js +="]"
    _key(js,False, "eta_index")
    js +="["
    for j in range(m.n_eta):  # small-loop(the ETAs)
        if j > 0:
            js +=", "
        js +=String(m.eta_our[j]) if m.eta_our[j] >= 0 else String("null")
    js +="]"
    # $TABLE
    _key(js,False, "tables")
    js +="["
    for t in range(len(m.tbl_file)):  # small-loop(the tables)
        if t > 0:
            js +=", "
        js +="{"
        _key(js,True, "file")
        js +=_json_str(m.tbl_file[t])
        _key(js,False, "items")
        js +="["
        var first = True
        for i in range(len(m.tb_item)):  # small-loop(the table items)
            if m.tb_of[i] == t:
                if not first:
                    js +=", "
                first = False
                js +="[" + _json_str(m.tb_item[i]) + ", "
                js +=_json_str(m.tb_src[i]) if m.tb_src[i] != "" else String("null")
                js +="]"
        js +="]}"
    js +="]"
    _key(js,False, "notes")
    js +=_strs(m.notes)
    js +="}"
    return js^


# ---------------------------------------------------------------- the entry


def _read(aa: Int, na: Int, pp: Int, np: Int, nf: Int) raises -> Int:
    if na != NMTRAN_ADDRESSES or np != NMTRAN_INTS or nf != NMTRAN_FLOATS or aa == 0 or pp == 0:
        raise Error("RuntimeError: read_nmtran entry ABI: invalid request spans")
    var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=pp)
    var count = Int(p[unsafe_offset=0])
    var capacity = Int(p[unsafe_offset=1])
    if count < 0 or (count > 0 and a[unsafe_offset=0] == 0) or a[unsafe_offset=1] == 0 or capacity < 0:
        raise Error("RuntimeError: read_nmtran entry ABI: invalid text or output")
    var bytes = List[UInt8](capacity=count)
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=0])
    for i in range(count):  # small-loop(the argument's bytes, once per call)
        bytes.append(src[unsafe_offset=i])
    var arg = String(StringSlice(unsafe_from_utf8=Span(bytes)))
    var base = String("")
    var text = nmtran_text(arg, base)
    var m = nmtran_parse(text, base)
    var spec = nmtran_spec_json(m)
    var sb = spec.as_bytes()
    var n = len(sb)
    if n > capacity:
        raise Error("ValueError: mojolearn core: the control stream's specification has " + String(n)
                    + " bytes, more than read_nmtran's output bound " + String(capacity))
    var dst = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=1])
    for i in range(n):  # small-loop(the specification's bytes, once per call)
        dst[unsafe_offset=i] = sb[i]
    return n


def nmtran_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                    sink: NativeDescriptorError) abi("C") -> Int:
    """The read_nmtran entry (NMTRAN_ABI; module note). The result word: the specification's byte count."""
    try:
        if operation != NMTRAN_OP_READ:
            raise Error("RuntimeError: read_nmtran entry: unknown operation " + String(operation))
        var n = _read(aa, na, pp, np, nf)
        if result:
            # (lane w930: a control stream's text read on the host says so: core/host_ran.mojo)
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = function_ran_on_cpu(n)
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
