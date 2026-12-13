// SPDX-License-Identifier: Apache-2.0
//
// THE MEMBER CASE INTERPRETER of the Rust runner (lane mrun-g1, 2026-12-09; version 2: lane mrun2-g1; the form:
// docs/plans/CONFORMANCE_MEMBER_CASES.md sections 3 to 5 and 8; the records: tools/ops/conformance_cases.py
// `member_records`; THE REFERENCE: src/capi/tests/member_cases_run.h, whose function each piece names in brackets). A
// module of tests/conformance.rs (its Node, case_value, stated_float, repository_text, each). Each M record is ONE CASE
// replayed through the crate's PUBLIC API: the case's estimator made by name (Estimator::new), then each call in order:
// a method by its Python name (Estimator::call_member: X, y, Options' keywords, sample weight and Options::array for the
// arrays its block takes), an attribute (attribute_stored, attribute_shape), a save (save_bytes,
// Estimator::model_format), a load (Estimator::load_any), a make, a clone (clone_unfitted), set_params, a digest
// (digest); version 2: a public function (call_function), a RESULT attribute (attribute_result: the `result` call, its
// states or its value's fields by the RESULT's names; lane rust-offered, was attribute_estimators, states only), the
// training digest
// (training_digest), get_params()[key] (get_param), state outputs taken as estimators (Outputs::take_estimators). After
// each call the refusal that applies on this library's column, else every expectation that applies. NO per-case code.
//
// Every word of the C interpreter is implemented with its meaning, version 2's included (WORDS; a case naming another
// word FAILS naming it). An X / y / sample_weight of any element type the core takes goes DESCRIBED (lane thin8-g1's
// `Described`: u8, u32, i8, bf16, complex, bool; was SKIPPED). Lane thin9-g1 (were SKIPPED): a `framework` make is
// Estimator::from_framework; a `ctor` make ("SCVI.load") is Estimator::new, of the class the core answers; `states`
// read from (family, handle) words are adopted by Estimator::from_raw; a dict value with text values is Dict::Mixed; a
// TEXT X is View::from(&PackedText). Lane del-g1 (core12; was SKIPPED): a fit stating a classes COUNT above 0 (class
// codes, the C form) passes its int32 y as Target::codes (member_fit's `classes`, a named fit's "__classes__"). What
// Rust reads differently: the
// `result` call answers the models of attribute_result's states: its field `<name>` holds one element per model (a state
// handle is not public: the elements read NaN; `count` and the states are exact) and "family" their families; a
// get_param answers its kind and its number / integer / text by the ParamValue's form (handle 0).
//
// OWNERSHIP: every model of a case is dropped (freed) at the case's end, BEFORE the input buffers it may borrow (the
// header's BORROWED INPUTS rule: the slots are cleared first, then `keep`, declared after them, drops; a moved Vec
// keeps its heap buffer).
// A failing check names the case (lane.name), the call index and its op.
//
// PARALLEL PLAN: the cases are independent units, run over every core by `each` (MOJOLEARN_TEST_WORKERS caps them); the
// core's process lock serializes the calls of a kind that is not free-threaded. Each case's files have unique names.

use super::*;
use mojolearn::{AttributeResult, Bf16, Described, Dict, DictValue, Layout, NdArray, Nested, ParamValue, View};
use mojolearn_sys as sys;
use std::collections::HashMap;

/// One output read as data [mc_field].
#[derive(Clone, Default)]
struct Field {
    dtype: i64,
    shape: Vec<i64>,
    values: Vec<f64>,
    text: Vec<u8>,
    is_text: bool,
    none: bool,
    /// the bytes as stored (`bits`; a reshaped input)
    raw: Vec<u8>,
    /// the output as the crate read it (an input of a later call)
    source: Option<FunctionOutput>,
}

#[derive(Default)]
struct Slot {
    model: Option<Estimator>,
    outs: Option<Outputs>,
    value: f64,
    fields: Vec<(String, Field)>,
    bytes: Option<Vec<u8>>,
    /// version 2 `states`: the models of an output (a function's States, a `result` call's), taken once, by index
    taken: HashMap<String, Vec<Option<Estimator>>>,
}

/// An input array the case owns (kept to the case's end).
enum Owned {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    U8(Vec<u8>),
    U32(Vec<u32>),
    I8(Vec<i8>),
    C64(Vec<[f32; 2]>),
    C128(Vec<[f64; 2]>),
    Bf16(Vec<Bf16>),
    Bool(Vec<bool>),
    Text(PackedText),
    Nd(NdArray),
}

struct Input {
    key: String,
    to: String,
    shape: Vec<usize>,
    owned: Owned,
}

struct Case<'c> {
    // (Rust drops fields in declaration order: the slots (every model) before `keep`, the input buffers they may
    // borrow; run_case also clears the slots first, explicitly)
    slots: Vec<(String, Slot)>,
    keep: Vec<Vec<Input>>,
    lane: String,
    name: String,
    call: i64,
    op: String,
    col: &'c mojolearn::Column,
    failures: Vec<String>,
    /// a SKIP reason met while running (the case is reported SKIPPED, never passed)
    skip: Option<String>,
}

impl Case<'_> {
    fn fail(&mut self, what: String) {
        let at = if self.call < 0 { "(the make)".to_owned() } else { format!("call {} ({})", self.call, self.op) };
        self.failures.push(format!("member case {}.{} {at}: {what}", self.lane, self.name));
    }

    // (the latest of a name: an unnamed answer is kept under "" until the case's end, read by its own expectations)
    fn slot(&self, name: &str) -> Option<&Slot> {
        self.slots.iter().rev().find(|(k, _)| k == name).map(|(_, s)| s)
    }

    fn slot_mut(&mut self, name: &str) -> Option<&mut Slot> {
        self.slots.iter_mut().rev().find(|(k, _)| k == name).map(|(_, s)| s)
    }

    fn model(&self, name: &str) -> Option<&Estimator> {
        self.slot(name).and_then(|s| s.model.as_ref())
    }
}

// [mc_column_matches]: Some(true) this column, Some(false) another, None a word this runner does not know (the function
// cases read it too, lane r8-cpp-rust)
pub(super) fn column_matches(word: &str, col: &mojolearn::Column) -> Option<bool> {
    let gpu = col.device == Device::Gpu;
    let fast = col.mode == Mode::Fast;
    Some(match word {
        "" | "any" => true,
        "cpu" => !gpu,
        "gpu" => gpu,
        "identical" => !fast,
        "fast" => fast,
        "gpu_identical" => gpu && !fast,
        "gpu_fast" => gpu && fast,
        "gpu_fast_cuda_hip" => gpu && fast && matches!(col.vendor, mojolearn::Vendor::Cuda | mojolearn::Vendor::Hip),
        _ => return None,
    })
}

// [mc_case_dir, mc_text]: {case_dir} is $MOJOLEARN_CASE_DIR, else build/capi of the repository root
fn case_dir() -> String {
    match std::env::var("MOJOLEARN_CASE_DIR") {
        Ok(d) if !d.is_empty() => d,
        _ => repository_text("build/capi"),
    }
}

fn case_text(s: &str) -> String {
    repository_text(&s.replace("{case_dir}", &case_dir()))
}

fn number(n: &Node) -> f64 {
    stated_float(n).unwrap_or(0.0)
}

// ---- data [mc_element, mc_field_values, mc_word] --------------------------------------------------------------------

fn half(h: u16) -> f64 {
    let (e, m) = (i32::from((h >> 10) & 31), f64::from(h & 1023));
    let v = match e {
        0 => m * 2f64.powi(-24),
        31 if m != 0.0 => f64::NAN,
        31 => f64::INFINITY,
        _ => (m + 1024.0) * 2f64.powi(e - 25),
    };
    if h & 0x8000 != 0 {
        -v
    } else {
        v
    }
}

/// The bytes of one element as stored (a complex dtype: one PART; 0 for a dtype with none) [mc_element_bytes].
fn part_bytes(dtype: i64) -> usize {
    match dtype {
        sys::MOJOLEARN_DTYPE_U8 | sys::MOJOLEARN_DTYPE_I8 | sys::MOJOLEARN_DTYPE_BOOL | sys::MOJOLEARN_DTYPE_TEXT => 1,
        sys::MOJOLEARN_DTYPE_F16 | sys::MOJOLEARN_DTYPE_BF16 | sys::MOJOLEARN_DTYPE_I16 | sys::MOJOLEARN_DTYPE_U16 => 2,
        sys::MOJOLEARN_DTYPE_F32 | sys::MOJOLEARN_DTYPE_I32 | sys::MOJOLEARN_DTYPE_U32 | sys::MOJOLEARN_DTYPE_C64 => 4,
        sys::MOJOLEARN_DTYPE_F64
        | sys::MOJOLEARN_DTYPE_I64
        | sys::MOJOLEARN_DTYPE_U64
        | sys::MOJOLEARN_DTYPE_C128
        | sys::MOJOLEARN_DTYPE_ESTIMATOR
        | sys::MOJOLEARN_DTYPE_DATETIME_NS => 8,
        _ => 0,
    }
}

fn element(b: &[u8], dtype: i64, i: usize) -> f64 {
    let at = |n: usize| -> [u8; 8] {
        let mut w = [0u8; 8];
        w[..n].copy_from_slice(&b[n * i..n * i + n]);
        w
    };
    match dtype {
        sys::MOJOLEARN_DTYPE_F32 | sys::MOJOLEARN_DTYPE_C64 => {
            let w = at(4);
            f64::from(f32::from_ne_bytes([w[0], w[1], w[2], w[3]]))
        }
        sys::MOJOLEARN_DTYPE_F64 | sys::MOJOLEARN_DTYPE_C128 => f64::from_ne_bytes(at(8)),
        sys::MOJOLEARN_DTYPE_I32 => {
            let w = at(4);
            f64::from(i32::from_ne_bytes([w[0], w[1], w[2], w[3]]))
        }
        sys::MOJOLEARN_DTYPE_U32 => {
            let w = at(4);
            f64::from(u32::from_ne_bytes([w[0], w[1], w[2], w[3]]))
        }
        sys::MOJOLEARN_DTYPE_I64 | sys::MOJOLEARN_DTYPE_ESTIMATOR | sys::MOJOLEARN_DTYPE_DATETIME_NS => {
            i64::from_ne_bytes(at(8)) as f64
        }
        sys::MOJOLEARN_DTYPE_U8 | sys::MOJOLEARN_DTYPE_BOOL => f64::from(b[i]),
        sys::MOJOLEARN_DTYPE_I8 => f64::from(b[i] as i8),
        sys::MOJOLEARN_DTYPE_F16 => {
            let w = at(2);
            half(u16::from_ne_bytes([w[0], w[1]]))
        }
        sys::MOJOLEARN_DTYPE_BF16 => {
            let w = at(2);
            f64::from(f32::from_bits(u32::from(u16::from_ne_bytes([w[0], w[1]])) << 16))
        }
        _ => f64::NAN,
    }
}

/// Element i of a field as an exact int64 (a tensor id, a count: never through a double when stored as int64)
/// [mc_word].
fn word(f: &Field, i: usize) -> i64 {
    if matches!(f.dtype, sys::MOJOLEARN_DTYPE_I64 | sys::MOJOLEARN_DTYPE_ESTIMATOR) && (i + 1) * 8 <= f.raw.len() {
        let mut w = [0u8; 8];
        w.copy_from_slice(&f.raw[8 * i..8 * i + 8]);
        return i64::from_ne_bytes(w);
    }
    f.values.get(i).map_or(0, |&v| v as i64)
}

/// The family of a live state's class [mc_class + mojolearn_estimator_describe]: a handle answered without its family
/// (a function's scalar handle_of output) is adopted with the family of the class the core keeps for it; None when the
/// core answers no class (not a live state).
fn family_of_state(state: i64) -> Option<i64> {
    let mut length = 0i64;
    // SAFETY: buf NULL with cap 0 asks the length (text buffer protocol); length a live local.
    if unsafe { sys::mojolearn_estimator_class(state, std::ptr::null_mut(), 0, &mut length) } != 0 || length <= 0 {
        return None;
    }
    let mut buf = vec![0u8; length as usize + 1];
    // SAFETY: buf holds length + 1 writable bytes (the class and its NUL); length a live local.
    if unsafe { sys::mojolearn_estimator_class(state, buf.as_mut_ptr().cast(), length + 1, &mut length) } != 0 {
        return None;
    }
    let (mut family, mut kind, mut n_params) = (-1i64, 0i64, 0i64);
    // SAFETY: buf is NUL-terminated (written by the core within its length + 1 bytes); the three words live locals.
    let rc = unsafe { sys::mojolearn_estimator_describe(buf.as_ptr().cast(), &mut family, &mut kind, &mut n_params) };
    (rc == 0 && family >= 0).then_some(family)
}

/// The bytes the crate holds an array in (its ArrayData, in the stored dtype's layout).
fn bytes_of(a: &NdArray) -> Vec<u8> {
    match a.data() {
        ArrayData::F32(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
        ArrayData::F64(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
        ArrayData::I32(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
        ArrayData::I64(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
        ArrayData::U8(v) => v.clone(),
    }
}

fn array_field(a: &NdArray) -> Field {
    let dtype = a.dtype();
    let raw = bytes_of(a);
    let size = part_bytes(dtype).max(1);
    let values = (0..raw.len() / size).map(|i| element(&raw, dtype, i)).collect();
    Field { dtype, shape: a.shape().iter().map(|&e| e as i64).collect(), values, raw, ..Field::default() }
}

fn scalar_field(v: f64) -> Field {
    Field {
        dtype: sys::MOJOLEARN_DTYPE_F64,
        values: vec![v],
        raw: v.to_ne_bytes().to_vec(),
        source: Some(FunctionOutput::Scalar(v)),
        ..Field::default()
    }
}

fn text_field(s: &str) -> Field {
    Field { dtype: sys::MOJOLEARN_DTYPE_TEXT, text: s.as_bytes().to_vec(), is_text: true, ..Field::default() }
}

/// One output of a RESULT as data [mc_result_field].
fn output_field(o: &FunctionOutput) -> Field {
    let mut f = match o {
        FunctionOutput::Scalar(v) => scalar_field(*v),
        FunctionOutput::Array(a) => array_field(a),
        FunctionOutput::Texts(t) => {
            let mut f = text_field("");
            for s in t {
                f.text.extend_from_slice(s.as_bytes());
                f.text.push(0);
            }
            f.shape = vec![t.len() as i64];
            f
        }
        FunctionOutput::Text(s) => {
            let mut f = text_field(s);
            f.text.push(0);
            f
        }
        FunctionOutput::Bool(b) => {
            let mut f = scalar_field(f64::from(u8::from(*b)));
            f.dtype = sys::MOJOLEARN_DTYPE_BOOL;
            f
        }
        // version 2: NEW states (an ESTIMATOR output): one element per state (a handle is not public: NaN)
        FunctionOutput::States(h) => Field {
            dtype: sys::MOJOLEARN_DTYPE_ESTIMATOR,
            shape: vec![h.len() as i64],
            values: vec![f64::NAN; h.len()],
            ..Field::default()
        },
        FunctionOutput::None => Field { dtype: sys::MOJOLEARN_DTYPE_NONE, none: true, ..Field::default() },
        // lane adopt-rust-mojo (get_params): a list / tuple of NUMBERS (a tuple parameter's (2, 3), which the C reads
        // as its one rank-1 field) as its elements in order, rank 1, the first item's dtype; any other container no
        // element (its leaves are read by their dotted names)
        FunctionOutput::List(items) | FunctionOutput::Tuple(items)
            if !items.is_empty() && items.iter().all(|o| matches!(o, FunctionOutput::Array(a) if a.shape().is_empty())
                                                       || matches!(o, FunctionOutput::Scalar(_))) =>
        {
            let parts: Vec<Field> = items.iter().map(output_field).collect();
            Field {
                dtype: parts[0].dtype,
                shape: vec![parts.len() as i64],
                values: parts.iter().flat_map(|p| p.values.iter().copied()).collect(),
                raw: parts.iter().flat_map(|p| p.raw.iter().copied()).collect(),
                ..Field::default()
            }
        }
        _ => Field { dtype: -1, ..Field::default() },
    };
    f.source = Some(o.clone());
    f
}

/// A RESULT attribute's VALUE as this slot's fields (lane rust-offered; the `result` call): by the RESULT's own names,
/// as the C reference reads them flat: a mapping's fields by key, a list's or tuple's items by index ("0", "1": the
/// core's names of a listed root), each nested one "<a>.<b>" (the container itself listed too); a single value under
/// the attribute's name.
fn result_fields(name: &str, path: &str, v: &FunctionOutput, out: &mut Vec<(String, Field)>) {
    let at = |k: &str| if path.is_empty() { k.to_owned() } else { format!("{path}.{k}") };
    match v {
        FunctionOutput::Map(m) => {
            for (k, o) in m.iter() {
                let p = at(k);
                out.push((p.clone(), output_field(o)));
                result_fields(name, &p, o, out);
            }
        }
        FunctionOutput::List(items) | FunctionOutput::Tuple(items) => {
            for (i, o) in items.iter().enumerate() {
                let p = at(&i.to_string());
                out.push((p.clone(), output_field(o)));
                result_fields(name, &p, o, out);
            }
        }
        _ if path.is_empty() => out.push((name.to_owned(), output_field(v))),
        _ => {}
    }
}

/// Output `name` of a method's or function's answer, as the C runner reads the RESULT field of that name: a dotted name
/// walks the nested value (a mapping by key, a list by index), and a sparse matrix's part ("graph.indptr", "indices",
/// "data": a leaf) is its elements as a list of numbers. The function runner reads its expectations through it too
/// (was `Outputs::get` there: "no output test.0", "graph.indptr", "total.0", "resampled.0").
pub(super) fn named_output<'o>(outs: &'o Outputs, name: &str) -> Option<std::borrow::Cow<'o, FunctionOutput>> {
    let parts: Vec<&str> = name.split('.').collect();
    // the listed root (a RESULT whose root "" is a list / tuple: split's (train, test) pairs, inverse_transform's cut
    // label sets, dropout's (y, key) pair): the crate answers it as ONE item named "", whose items the C runner reads
    // as the fields "0", "1", "0.1": walked from the first part (was "no output 0", "no output 0.0")
    let (mut at, first) = match outs.get(parts[0]) {
        Some(o) => (o, 1),
        None => match outs.get("") {
            Some(root @ (FunctionOutput::List(_) | FunctionOutput::Tuple(_))) if !parts[0].is_empty() => (root, 0),
            _ => return None,
        },
    };
    for (k, &p) in parts.iter().enumerate().skip(first) {
        at = match at {
            FunctionOutput::Map(m) => m.get(p)?,
            FunctionOutput::List(items) | FunctionOutput::Tuple(items) => items.get(p.parse::<usize>().ok()?)?,
            FunctionOutput::Sparse(s) if k + 1 == parts.len() => {
                let numbers: Vec<f64> = match p {
                    "indptr" => s.indptr.as_ref()?.iter().map(|&x| x as f64).collect(),
                    "indices" => s.indices.as_ref()?.iter().map(|&x| x as f64).collect(),
                    "data" => s.data.clone(),
                    _ => return None,
                };
                return Some(std::borrow::Cow::Owned(FunctionOutput::List(
                    numbers.into_iter().map(FunctionOutput::Scalar).collect(),
                )));
            }
            _ => return None,
        };
    }
    Some(std::borrow::Cow::Borrowed(at))
}

// [mc_read_quiet]: output `name` of slot `sname` ("" its one output: its one data output, else its one scalar (a
// function's), else the call's number); `quiet` records nothing (the `absent` check)
fn read_as(c: &mut Case<'_>, sname: &str, name: &str, quiet: bool) -> Option<Field> {
    let Some(s) = c.slot(sname) else {
        if !quiet {
            c.fail(format!("{sname}: no earlier result (refused, or never made)"));
        }
        return None;
    };
    if let Some(outs) = &s.outs {
        let mut name = name.to_owned();
        if name.is_empty() {
            let data: Vec<String> =
                outs.iter().filter(|(_, o)| !matches!(o, FunctionOutput::Scalar(_))).map(|(k, _)| k.to_owned()).collect();
            let scalars: Vec<String> =
                outs.iter().filter(|(_, o)| matches!(o, FunctionOutput::Scalar(_))).map(|(k, _)| k.to_owned()).collect();
            match (data.len(), scalars.len()) {
                (1, _) => name.clone_from(&data[0]),
                (0, 1) => name.clone_from(&scalars[0]),
                (0, 0) => return Some(scalar_field(s.value)),
                (d, k) => {
                    if !quiet {
                        c.fail(format!("{sname} answers {} outputs: the expectation names one (of)", d + k));
                    }
                    return None;
                }
            }
        }
        if let Some(o) = named_output(outs, &name) {
            return Some(output_field(&o));
        }
        if name == "value" {
            return Some(scalar_field(s.value));
        }
        if !quiet {
            c.fail(format!("no output {name}"));
        }
        return None;
    }
    let found = s.fields.iter().find(|(k, _)| name.is_empty() || k == name).map(|(_, f)| f.clone());
    if found.is_none() && !quiet {
        c.fail(format!("{sname} holds no output {}", if name.is_empty() { "(its one)" } else { name }));
    }
    found
}

fn read(c: &mut Case<'_>, sname: &str, name: &str) -> Option<Field> {
    read_as(c, sname, name, false)
}

// [mc_read_ref]: "$k" or "$k.field"
fn read_ref(c: &mut Case<'_>, reference: &str) -> Option<Field> {
    let (head, field) = reference.split_once('.').unwrap_or((reference, ""));
    read(c, head, field)
}

// ---- inputs [mc_values_h, mc_construct, mc_arrays] ------------------------------------------------------------------

/// version 2 `refs` [mc_ref_handles, mc_joined]: an estimator list ("drop" / "passthrough"), named by `names` ([]: a
/// plain list).
fn refs_value(c: &mut Case<'_>, v: &Node) -> Option<Value> {
    let mut items = Vec::new();
    for r in v.get("refs").items() {
        let reference = r.str_or("");
        items.push(match reference {
            "drop" => Nested::Drop,
            "passthrough" => Nested::Passthrough,
            _ => match c.model(reference) {
                Some(m) => Nested::from(m),
                None => {
                    c.fail(format!("refs: {reference} is no state of this case"));
                    return None;
                }
            },
        });
    }
    let names: Vec<String> = v.get("names").items().iter().map(|n| n.str_or("").to_owned()).collect();
    Some(Value::EstimatorList { names: (!names.is_empty()).then_some(names), items })
}

/// version 2 `dict` [mc_value_dict]: text or numeric keys with number values; text keys with text values too
/// (Dict::Mixed).
fn dict_value(_c: &mut Case<'_>, v: &Node) -> Option<Value> {
    let keys = v.get("dict_keys").items();
    let numbers: Vec<f64> = v.get("dict_numbers").items().iter().map(number).collect();
    let at = |k: usize| numbers.get(k).copied().unwrap_or(0.0);
    let texts: Vec<&str> = v.get("dict_texts").items().iter().map(|t| t.str_or("")).collect();
    if texts.iter().any(|t| !t.is_empty()) {
        return Some(Value::Dict(Dict::Mixed(
            keys.iter()
                .enumerate()
                .map(|(k, key)| {
                    let item = match texts.get(k) {
                        Some(t) if !t.is_empty() => DictValue::Text((*t).to_owned()),
                        _ => DictValue::Number(at(k)),
                    };
                    (key.str_or("").to_owned(), item)
                })
                .collect(),
        )));
    }
    Some(Value::Dict(if matches!(v.get("numeric_keys"), Node::Bool(true)) {
        Dict::Numbers(keys.iter().enumerate().map(|(k, key)| (key.str_or("").trim().parse().unwrap_or(f64::NAN), at(k))).collect())
    } else {
        Dict::Text(keys.iter().enumerate().map(|(k, key)| (key.str_or("").to_owned(), at(k))).collect())
    }))
}

/// A call value as the Value passed [mc_values_h] (version 2: refs, dict, array, from).
fn call_value(c: &mut Case<'_>, v: &Node) -> Option<Value> {
    let items = |k: &str| v.get(k).items().to_vec();
    let kind = v.get("kind").str_or("");
    if let Some(from) = v.get("from").text() {
        // version 2 `from`: the value read from an earlier output (int / float: its first element; integers: its
        // elements as int64; tensors: the ids)
        let f = read_ref(c, from)?;
        if matches!(kind, "int" | "float") && f.values.is_empty() {
            c.fail(format!("value {}: {from} holds no element", v.get("key").str_or("")));
            return None;
        }
        let ids = || (0..f.values.len()).map(|i| word(&f, i)).collect::<Vec<i64>>();
        return Some(match kind {
            "int" => Value::Int(word(&f, 0)),
            "float" => Value::Float(f.values[0]),
            "integers" => Value::Integers { data: ids(), cols: 0 },
            "tensors" => Value::Tensors(ids()),
            _ => {
                c.fail(format!("a from value of kind {kind} this runner does not know"));
                return None;
            }
        });
    }
    Some(match kind {
        "int" => Value::Int(v.get("integer").int().unwrap_or(0)),
        "float" => Value::Float(number(v.get("number"))),
        "bool" => Value::Bool(v.get("integer").int().unwrap_or(0) != 0),
        "str" => Value::Text(case_text(v.get("text").str_or(""))),
        "None" => Value::None,
        "numbers" => Value::Numbers(items("tuple").iter().map(number).collect()),
        "integers" => Value::integers(&items("integers").iter().map(|x| x.int().unwrap_or(0)).collect::<Vec<_>>()),
        "texts" => Value::texts(&items("texts").iter().map(|x| case_text(x.str_or(""))).collect::<Vec<_>>()),
        "estimator" => {
            let reference = v.get("ref").str_or("");
            match c.model(reference) {
                Some(m) => Value::from(m),
                None => {
                    c.fail(format!("value {}: {reference} is no state of this case", v.get("key").str_or("")));
                    return None;
                }
            }
        }
        "estimators" => return refs_value(c, v),
        "dict" => return dict_value(c, v),
        // version 2 `array_value`: MOJOLEARN_VALUE_ARRAY, the elements and their cols (0 a vector)
        "array" => Value::Array { data: items("tuple").iter().map(number).collect(), cols: v.get("cols").usize() },
        kind => {
            c.fail(format!("a value of kind {kind} this runner does not know"));
            return None;
        }
    })
}

/// The construct values (the E records' form: case_value; version 2: estimator / estimators, dict, integers, texts) as
/// Params [mc_construct]; None: one this runner cannot pass (recorded, or c.skip).
fn construct(c: &mut Case<'_>, list: &Node) -> Option<Params> {
    let mut p = Params::new();
    for k in list.items() {
        let kind = k.get("kind").str_or("");
        let param = k.get("param").str_or("");
        let given = match kind {
            "estimator" => {
                let reference = k.get("ref").str_or("");
                match c.model(reference) {
                    Some(m) => Value::from(m),
                    None => {
                        c.fail(format!("construct {param}: {reference} is no state of this case"));
                        return None;
                    }
                }
            }
            "estimators" => refs_value(c, k)?,
            "dict" => dict_value(c, k)?,
            "integers" => Value::integers(&k.get("value").items().iter().map(|x| x.int().unwrap_or(0)).collect::<Vec<_>>()),
            "texts" => Value::texts(&k.get("value").items().iter().map(|x| case_text(x.str_or(""))).collect::<Vec<_>>()),
            _ => match case_value(kind, k.get("value"), k.get("cols").usize()) {
                Ok(CaseValue::Str(s)) => Value::Text(case_text(&s)),
                Ok(v) => value(&v),
                Err(why) => {
                    c.fail(format!("a construct value this runner cannot pass: {why}"));
                    return None;
                }
            },
        };
        p.set(param, given);
    }
    Some(p)
}

fn hex_digit(ch: u8) -> Option<u64> {
    (ch as char).to_digit(16).map(u64::from)
}

/// One hexadecimal word of 2 x size digits (most significant first) as its `size` bytes in the host's order
/// [mc_bits_bytes].
fn hex_word(w: &str, size: usize) -> Option<Vec<u8>> {
    if !(1..=8).contains(&size) || w.len() != 2 * size {
        return None;
    }
    let mut u = 0u64;
    for ch in w.bytes() {
        u = (u << 4) | hex_digit(ch)?;
    }
    Some(match size {
        8 => u.to_ne_bytes().to_vec(),
        4 => (u as u32).to_ne_bytes().to_vec(),
        2 => (u as u16).to_ne_bytes().to_vec(),
        _ => vec![u as u8],
    })
}

/// Element (or complex part) i of a buffer of `dtype` written from d (a float dtype) or w (an integer dtype; BF16 its
/// bits) [mc_store].
fn store(b: &mut [u8], dtype: i64, i: usize, d: f64, w: i64) {
    match dtype {
        sys::MOJOLEARN_DTYPE_F32 | sys::MOJOLEARN_DTYPE_C64 => b[4 * i..4 * i + 4].copy_from_slice(&(d as f32).to_ne_bytes()),
        sys::MOJOLEARN_DTYPE_F64 | sys::MOJOLEARN_DTYPE_C128 => b[8 * i..8 * i + 8].copy_from_slice(&d.to_ne_bytes()),
        sys::MOJOLEARN_DTYPE_I32 => b[4 * i..4 * i + 4].copy_from_slice(&(w as i32).to_ne_bytes()),
        sys::MOJOLEARN_DTYPE_U32 => b[4 * i..4 * i + 4].copy_from_slice(&(w as u32).to_ne_bytes()),
        sys::MOJOLEARN_DTYPE_I64 => b[8 * i..8 * i + 8].copy_from_slice(&w.to_ne_bytes()),
        sys::MOJOLEARN_DTYPE_BF16 => b[2 * i..2 * i + 2].copy_from_slice(&(w as u16).to_ne_bytes()),
        sys::MOJOLEARN_DTYPE_I8 => b[i] = (w as i8) as u8,
        _ => b[i] = w as u8, // U8, BOOL
    }
}

/// version 2 `fill` [mc_fill_bytes]: n elements (parts) of `dtype` generated; each operation its own statement (Rust
/// never fuses a multiply and an add), so every language makes the same words. None: an unknown rule.
fn fill_bytes(fill: &Node, dtype: i64, n: usize) -> Option<Vec<u8>> {
    let rule = fill.get("rule").str_or("");
    let real = matches!(dtype, sys::MOJOLEARN_DTYPE_F32 | sys::MOJOLEARN_DTYPE_F64 | sys::MOJOLEARN_DTYPE_C64 | sys::MOJOLEARN_DTYPE_C128);
    let (start, step, stop) = (number(fill.get("start")), number(fill.get("step")), number(fill.get("stop")));
    let (lo, hi) = (number(fill.get("lo")), number(fill.get("hi")));
    let values: Vec<f64> = fill.get("values").items().iter().map(number).collect();
    let times = fill.get("times").int().unwrap_or(0);
    let mut x = fill.get("seed").int().unwrap_or(0);
    let mut b = vec![0u8; n * part_bytes(dtype).max(1)];
    let d = if rule == "linspace" && n > 1 { (stop - start) / (n - 1) as f64 } else { 0.0 };
    for i in 0..n {
        let mut w = 0i64;
        let v = match rule {
            "arange" => start + i as f64 * step,
            "linspace" if i == n - 1 && n > 1 => stop,
            "linspace" => start + i as f64 * d,
            "lcg" => {
                x = (48271 * x) % 2147483647; // exact in int64
                if real {
                    let u = x as f64 / 2147483647.0;
                    let span = hi - lo;
                    lo + span * u
                } else {
                    let (ilo, ihi) = (lo as i64, hi as i64);
                    w = ilo + x % (ihi - ilo + 1);
                    w as f64
                }
            }
            "tile" if !values.is_empty() => values[i % values.len()],
            "repeat" if !values.is_empty() && times > 0 => values[(i / times as usize) % values.len()],
            _ => return None,
        };
        if rule != "lcg" || real {
            w = v as i64;
        }
        store(&mut b, dtype, i, v, w);
    }
    Some(b)
}

/// The array of `dtype` whose stored bytes are `raw`, as a typed buffer (bits, fill, a reshaped output).
fn owned_of(dtype: i64, raw: &[u8]) -> Option<Owned> {
    fn chunks<const N: usize, T>(raw: &[u8], f: impl Fn([u8; N]) -> T) -> Vec<T> {
        raw.chunks_exact(N).map(|c| f(c.try_into().unwrap_or([0u8; N]))).collect()
    }
    Some(match dtype {
        sys::MOJOLEARN_DTYPE_F32 => Owned::F32(chunks(raw, f32::from_ne_bytes)),
        sys::MOJOLEARN_DTYPE_F64 => Owned::F64(chunks(raw, f64::from_ne_bytes)),
        sys::MOJOLEARN_DTYPE_I32 => Owned::I32(chunks(raw, i32::from_ne_bytes)),
        sys::MOJOLEARN_DTYPE_I64 => Owned::I64(chunks(raw, i64::from_ne_bytes)),
        sys::MOJOLEARN_DTYPE_U8 => Owned::U8(raw.to_vec()),
        sys::MOJOLEARN_DTYPE_U32 => Owned::U32(chunks(raw, u32::from_ne_bytes)),
        sys::MOJOLEARN_DTYPE_I8 => Owned::I8(raw.iter().map(|&b| b as i8).collect()),
        sys::MOJOLEARN_DTYPE_BOOL => Owned::Bool(raw.iter().map(|&b| b != 0).collect()),
        sys::MOJOLEARN_DTYPE_BF16 => Owned::Bf16(chunks(raw, |w: [u8; 2]| Bf16(u16::from_ne_bytes(w)))),
        sys::MOJOLEARN_DTYPE_C64 => Owned::C64(chunks(raw, |w: [u8; 8]| {
            [f32::from_ne_bytes([w[0], w[1], w[2], w[3]]), f32::from_ne_bytes([w[4], w[5], w[6], w[7]])]
        })),
        sys::MOJOLEARN_DTYPE_C128 => Owned::C128(chunks(raw, |w: [u8; 16]| {
            let (a, b) = w.split_at(8);
            [f64::from_ne_bytes(a.try_into().unwrap_or([0u8; 8])), f64::from_ne_bytes(b.try_into().unwrap_or([0u8; 8]))]
        })),
        _ => return None,
    })
}

fn dtype_of_word(word: &str) -> Option<i64> {
    if word == "BOOL" {
        return Some(sys::MOJOLEARN_DTYPE_BOOL);
    }
    dtype_word(word)
}

/// A record array {key, to, dtype, shape, data, ref; version 2: bits, fill, ref with shape (reshape)} as an owned
/// buffer [mc_arrays]; None: a failure (recorded).
fn input(c: &mut Case<'_>, a: &Node) -> Option<Input> {
    let key = a.get("key").str_or("").to_owned();
    let to = a.get("to").str_or("").to_owned();
    let shape: Vec<usize> = a.get("shape").items().iter().map(Node::usize).collect();
    let reference = a.get("ref").str_or("");
    if !reference.is_empty() {
        let f = read_ref(c, reference)?;
        if !shape.is_empty() && !f.is_text {
            // version 2 `reshape`: the same elements under another shape
            let (count, have) = (shape.iter().product::<usize>(), f.shape.iter().product::<i64>());
            if count as i64 != have {
                c.fail(format!("array {key}: {reference} holds {have} elements, the reshape asks {count}"));
                return None;
            }
            let Some(owned) = owned_of(f.dtype, &f.raw) else {
                c.fail(format!("array {key}: {reference} is of a dtype this runner cannot pass reshaped"));
                return None;
            };
            return Some(Input { key, to, shape, owned });
        }
        let shape: Vec<usize> = f.shape.iter().map(|&e| e as usize).collect();
        let owned = match f.source {
            Some(FunctionOutput::Array(nd)) => Owned::Nd(nd),
            Some(FunctionOutput::Texts(t)) => match PackedText::new(&t) {
                Ok(p) => Owned::Text(p),
                Err(e) => {
                    c.fail(format!("a text output passed on: {}", e.text()));
                    return None;
                }
            },
            Some(FunctionOutput::Scalar(v)) => Owned::F64(vec![v]),
            _ => {
                c.fail(format!("{reference}: an output of no array form passed as an array"));
                return None;
            }
        };
        return Some(Input { key, to, shape, owned });
    }
    let dtype_name = a.get("dtype").str_or("");
    if a.has("bits") || a.has("fill") {
        // version 2: the elements as IEEE / integer words, or generated by a fill rule
        let Some(dtype) = dtype_of_word(dtype_name) else {
            c.fail(format!("array {key}: a dtype {dtype_name} this runner does not know"));
            return None;
        };
        let parts = if matches!(dtype, sys::MOJOLEARN_DTYPE_C64 | sys::MOJOLEARN_DTYPE_C128) { 2 } else { 1 };
        let n = shape.iter().product::<usize>() * parts;
        let size = part_bytes(dtype);
        let raw = if a.has("bits") {
            let words = a.get("bits").items();
            if words.len() == n {
                words.iter().map(|w| hex_word(w.str_or(""), size)).collect::<Option<Vec<Vec<u8>>>>().map(|v| v.concat())
            } else {
                None
            }
        } else {
            fill_bytes(a.get("fill"), dtype, n)
        };
        let Some(owned) = raw.and_then(|r| owned_of(dtype, &r)) else {
            c.fail(format!("array {key}: its bits or fill could not be read"));
            return None;
        };
        return Some(Input { key, to, shape, owned });
    }
    let data = a.get("data").items();
    let ints = || data.iter().map(|x| x.int().unwrap_or_else(|| number(x) as i64));
    let floats = || data.iter().map(number);
    let pairs = |v: Vec<f64>| v.chunks(2).map(|p| [p[0], p.get(1).copied().unwrap_or(0.0)]).collect::<Vec<[f64; 2]>>();
    let owned = match dtype_name {
        "F32" => Owned::F32(floats().map(|x| x as f32).collect()),
        "F64" => Owned::F64(floats().collect()),
        "I32" => Owned::I32(ints().map(|x| x as i32).collect()),
        "I64" => Owned::I64(ints().collect()),
        "U8" => Owned::U8(ints().map(|x| x as u8).collect()),
        "U32" => Owned::U32(ints().map(|x| x as u32).collect()),
        "I8" => Owned::I8(ints().map(|x| x as i8).collect()),
        "BOOL" => Owned::Bool(ints().map(|x| x != 0).collect()),
        "BF16" => Owned::Bf16(ints().map(|x| Bf16(x as u16)).collect()), // (its bits, as the C stores them)
        "C64" => Owned::C64(pairs(floats().collect()).iter().map(|p| [p[0] as f32, p[1] as f32]).collect()),
        "C128" => Owned::C128(pairs(floats().collect())),
        "TEXT" => {
            let texts: Vec<&str> = data.iter().map(|x| x.str_or("")).collect();
            match PackedText::new(&texts) {
                Ok(p) => Owned::Text(p),
                Err(e) => {
                    c.fail(format!("a TEXT array: {}", e.text()));
                    return None;
                }
            }
        }
        other => {
            c.fail(format!("array {key}: a dtype {other} this runner does not know"));
            return None;
        }
    };
    Some(Input { key, to, shape, owned })
}

/// The array as a block entry (its own rank, extents and dtype).
fn block_ref(i: &Input) -> Result<ArrayRef<'_>, Error> {
    match &i.owned {
        Owned::F32(v) => ArrayRef::of(v, &i.shape),
        Owned::F64(v) => ArrayRef::of(v, &i.shape),
        Owned::I32(v) => ArrayRef::of(v, &i.shape),
        Owned::I64(v) => ArrayRef::of(v, &i.shape),
        Owned::U8(v) => ArrayRef::of(v, &i.shape),
        Owned::U32(v) => ArrayRef::of(v, &i.shape),
        Owned::I8(v) => ArrayRef::of(v, &i.shape),
        Owned::C64(v) => ArrayRef::of(v, &i.shape),
        Owned::C128(v) => ArrayRef::of(v, &i.shape),
        Owned::Bf16(v) => ArrayRef::of(v, &i.shape),
        Owned::Bool(v) => ArrayRef::bools(v, &i.shape),
        Owned::Text(p) => Ok(ArrayRef::from(p)),
        Owned::Nd(nd) => Ok(nd.as_array_ref()),
    }
}

/// The array as X / y / the weights in a real element type (rank 1 a vector, rank 2 rows x cols, rank 3 a sequence
/// batch); None: another element type (it goes DESCRIBED, `Described`).
fn real_view(i: &Input) -> Option<Result<View<'_>, String>> {
    fn shaped<'a, T: mojolearn::Element>(d: &'a [T], s: &[usize]) -> Result<View<'a>, String> {
        let r = match s.len() {
            0 | 1 => Ok(MatrixView::vector(d).into()),
            2 => MatrixView::new(d, s[0], s[1]).map(View::from),
            3 => View::sequences(d, s[0], s[1], s[2]),
            n => return Err(format!("an X of rank {n}")),
        };
        r.map_err(|e| e.text().to_owned())
    }
    let shape: &[usize] = match &i.owned {
        Owned::Nd(nd) => nd.shape(),
        _ => &i.shape,
    };
    Some(match (&i.owned, if let Owned::Nd(nd) = &i.owned { Some(nd.data()) } else { None }) {
        (Owned::F32(v), _) => shaped(v, shape),
        (Owned::F64(v), _) => shaped(v, shape),
        (Owned::I32(v), _) => shaped(v, shape),
        (Owned::I64(v), _) => shaped(v, shape),
        (Owned::Nd(nd), Some(ArrayData::F32(v))) if nd.dtype() == sys::MOJOLEARN_DTYPE_F32 => shaped(v, shape),
        (Owned::Nd(nd), Some(ArrayData::F64(v))) if nd.dtype() == sys::MOJOLEARN_DTYPE_F64 => shaped(v, shape),
        (Owned::Nd(nd), Some(ArrayData::I32(v))) if nd.dtype() == sys::MOJOLEARN_DTYPE_I32 => shaped(v, shape),
        (Owned::Nd(nd), Some(ArrayData::I64(v))) if nd.dtype() == sys::MOJOLEARN_DTYPE_I64 => shaped(v, shape),
        _ => return None,
    })
}

// ---- refusals and expectations [mc_refusal_here, mc_check_refusal, mc_close, mc_view_of, mc_other_side, mc_expect] ---

fn refusal_here<'n>(c: &Case<'_>, list: &'n Node) -> Option<&'n Node> {
    list.items().iter().find(|r| column_matches(r.get("column").str_or(""), c.col) == Some(true))
}

fn check_refusal(c: &mut Case<'_>, got: Option<String>, r: &Node) {
    let (how, want) = (r.get("match").str_or(""), r.get("text").str_or(""));
    let Some(got) = got else {
        c.fail(format!("was not refused (expected {how} \"{want}\")"));
        return;
    };
    let mut good = match how {
        "text" => got == want,
        "prefix" => got.starts_with(want),
        "contains" => got.contains(want),
        "not_contains" => !got.is_empty() && !got.contains(want),
        "any" => !got.is_empty(),
        _ => false,
    };
    // version 2 `contains_all`: the list's other phrases ("also") are in the words too
    good = good && r.get("also").items().iter().all(|p| got.contains(p.str_or("")));
    if !good {
        c.fail(format!("refused with\n  got:  {got}\n  want ({how}): {want}"));
    }
}

/// version 2 `or_served` [mc_or_served]
fn or_served(r: &Node) -> bool {
    matches!(r.get("or_served"), Node::Bool(true))
}

fn close(got: f64, want: f64, tol: f64, rtol: f64, absolute: bool) -> bool {
    let (got, want) = if absolute { (got.abs(), want.abs()) } else { (got, want) };
    if want.is_nan() {
        return got.is_nan();
    }
    if tol == 0.0 && rtol == 0.0 {
        return got.to_bits() == want.to_bits(); // the same bits
    }
    if want.is_infinite() {
        return got == want;
    }
    (got - want).abs() <= tol + rtol * want.abs()
}

/// lane fix-convc-audit: a TEXT output's values, each NUL-ended (a tail without its NUL is one more value)
fn text_values(t: &[u8]) -> Vec<&[u8]> {
    let mut v: Vec<&[u8]> = t.split(|&b| b == 0).collect();
    if t.last().map_or(true, |&b| b == 0) {
        v.pop();
    }
    v
}

fn first_text(t: &[u8]) -> String {
    String::from_utf8_lossy(t.split(|&b| b == 0).next().unwrap_or(&[])).into_owned()
}

/// version 2: a side of an expectation as a view (its selection, then its apply); rows x cols: the first axis and the
/// rest (rank 0 / 1: cols 1); idx: each selected element's flat index in the stored output (bits read its bytes).
struct ViewOf {
    v: Vec<f64>,
    idx: Vec<usize>,
    rows: usize,
    cols: usize,
}

// [mc_view_of]: the view of f under the expectation's `<prefix>at / row / col / apply` (prefix "" or "ref_"); None
// (recorded) when an index is outside the output
fn view_of(c: &mut Case<'_>, f: &Field, x: &Node, prefix: &str, what: &str) -> Option<ViewOf> {
    let n = f.values.len();
    let rows = match f.shape.first() {
        Some(&r) if r > 0 => r as usize,
        _ => n,
    };
    let cols = if rows > 0 { (n / rows).max(1) } else { 1 };
    let mut w = ViewOf { v: f.values.clone(), idx: (0..n).collect(), rows, cols };
    let key = |k: &str| format!("{prefix}{k}");
    let (at, row, col) = (x.get(&key("at")), x.get(&key("row")), x.get(&key("col")));
    let (has_at, has_row, has_col) = (x.has(&key("at")), x.has(&key("row")), x.has(&key("col")));
    if has_at || has_row || has_col {
        let ats = at.items();
        let m = if has_at { ats.len() } else if has_row && has_col { 1 } else if has_row { w.cols } else { w.rows };
        let mut rr = row.int().unwrap_or(0);
        let mut cc = col.int().unwrap_or(0);
        if rr < 0 {
            rr += w.rows as i64;
        }
        if cc < 0 {
            cc += w.cols as i64;
        }
        if (has_row && (rr < 0 || rr >= w.rows as i64)) || (has_col && (cc < 0 || cc >= w.cols as i64)) {
            c.fail(format!("{what}: {prefix}row / {prefix}col outside its {} x {}", w.rows, w.cols));
            return None;
        }
        let (rr, cc) = (rr as usize, cc as usize);
        let mut v = Vec::with_capacity(m);
        let mut idx = Vec::with_capacity(m);
        for i in 0..m {
            let flat: i64 = if has_at {
                let a = ats.get(i).and_then(|x| x.int()).unwrap_or(0);
                if a < 0 {
                    a + n as i64
                } else {
                    a
                }
            } else if has_row && has_col {
                (rr * w.cols + cc) as i64
            } else if has_row {
                (rr * w.cols + i) as i64
            } else {
                (i * w.cols + cc) as i64
            };
            if flat < 0 || flat >= n as i64 {
                c.fail(format!("{what}: element {flat} is outside its {n}"));
                return None;
            }
            v.push(w.v[flat as usize]);
            idx.push(flat as usize);
        }
        w = ViewOf { v, idx, rows: m, cols: 1 };
    }
    let apply = x.get(&key("apply")).str_or("");
    match apply {
        "" => {}
        "exp" | "log" | "sqrt" | "neg" | "abs" => {
            for e in &mut w.v {
                *e = match apply {
                    "exp" => e.exp(),
                    "log" => e.ln(),
                    "sqrt" => e.sqrt(),
                    "neg" => -*e,
                    _ => e.abs(),
                };
            }
        }
        "sort_rows" => {
            for r in w.v.chunks_mut(w.cols.max(1)) {
                r.sort_by(f64::total_cmp);
            }
        }
        "transpose" => {
            let mut t = vec![0.0; w.v.len()];
            for i in 0..w.rows {
                for j in 0..w.cols {
                    if let (Some(slot), Some(&e)) = (t.get_mut(j * w.rows + i), w.v.get(i * w.cols + j)) {
                        *slot = e;
                    }
                }
            }
            w = ViewOf { v: t, idx: Vec::new(), rows: w.cols, cols: w.rows };
        }
        _ => {
            // the reductions: one element (sum, mean, count, count_nonzero) or one a row (sum_rows, argmax_rows)
            let per_row = matches!(apply, "sum_rows" | "argmax_rows");
            let (m, span) = if per_row { (w.rows, w.cols) } else { (1, w.v.len()) };
            let mut v = Vec::with_capacity(m);
            for i in 0..m {
                let p = &w.v[(i * span).min(w.v.len())..((i + 1) * span).min(w.v.len())];
                v.push(match apply {
                    "argmax_rows" => {
                        let mut best = 0;
                        for (j, e) in p.iter().enumerate() {
                            if *e > p[best] {
                                best = j;
                            }
                        }
                        best as f64
                    }
                    "count" => span as f64,
                    "count_nonzero" => p.iter().filter(|e| **e != 0.0).count() as f64,
                    "mean" if span > 0 => p.iter().sum::<f64>() / span as f64,
                    "mean" => f64::NAN,
                    _ => p.iter().sum::<f64>(),
                });
            }
            w = ViewOf { v, idx: Vec::new(), rows: m, cols: 1 };
        }
    }
    Some(w)
}

// [mc_other_side]: the reference read, its ref_* view, then ref_scale / ref_shift and ref_plus / ref_minus element by
// element (a one-element side broadcast)
fn other_side(c: &mut Case<'_>, x: &Node, reference: &str, what: &str) -> Option<ViewOf> {
    let g = read_ref(c, reference)?;
    let mut w = view_of(c, &g, x, "ref_", what)?;
    if x.has("ref_scale") {
        let a = number(x.get("ref_scale"));
        w.v.iter_mut().for_each(|e| *e *= a);
    }
    if x.has("ref_shift") {
        let b = number(x.get("ref_shift"));
        w.v.iter_mut().for_each(|e| *e += b);
    }
    for (key, minus) in [("ref_plus", false), ("ref_minus", true)] {
        let Some(other) = x.get(key).text() else { continue };
        let h = read_ref(c, other)?;
        if h.values.len() != w.v.len() && h.values.len() != 1 {
            c.fail(format!("{what}: {other} holds {} elements, the other side {}", h.values.len(), w.v.len()));
            return None;
        }
        for (i, e) in w.v.iter_mut().enumerate() {
            let d = h.values[if h.values.len() == 1 { 0 } else { i }];
            *e = if minus { *e - d } else { *e + d };
        }
    }
    Some(w)
}

fn expect(c: &mut Case<'_>, sname: &str, x: &Node) {
    if column_matches(x.get("column").str_or(""), c.col) != Some(true) {
        return;
    }
    let of = x.get("of").str_or("");
    let (tol, rtol) = (number(x.get("tolerance")), number(x.get("rtol")));
    let absolute = matches!(x.get("abs"), Node::Bool(true));
    let what = if of.is_empty() { "its output" } else { of };
    if x.has("absent") {
        // version 2 `absent`: the call answers no output of that name
        if read_as(c, sname, of, true).is_some_and(|f| !f.none) {
            c.fail(format!("{what}: answered, expected absent"));
        }
        return;
    }
    let Some(f) = read(c, sname, of) else { return };
    if x.has("dtype") && Some(f.dtype) != dtype_of_word(x.get("dtype").str_or("")) {
        c.fail(format!("{what}: dtype {}, expected {}", f.dtype, x.get("dtype").str_or("")));
    }
    if x.has("shape") {
        let want: Vec<i64> = x.get("shape").items().iter().map(|e| e.int().unwrap_or(-1)).collect();
        // (version 2 `shape_any`: -1 any extent)
        let same = want.len() == f.shape.len() && want.iter().zip(&f.shape).all(|(w, g)| *w < 0 || w == g);
        if !same {
            c.fail(format!("{what}: shape {:?} differs from the expected shape {want:?}", f.shape));
        }
    }
    if f.is_text && (x.has("at") || x.has("count")) {
        // lane fix-convc-audit (the C runner's TEXT rules, src/capi/tests/member_cases_run.h): a TEXT output's values
        // are its NUL-ended strings (a tail without its NUL one more), never a numeric view, which a TEXT field does not
        // have: `count` counts them, `at` selects them for `text` (WaveletPacket.get_level's paths, woe_binning's dtype)
        let values = text_values(&f.text);
        if x.has("count") && Some(values.len() as i64) != x.get("count").int() {
            c.fail(format!("{what}: {} elements, expected {:?}", values.len(), x.get("count").int()));
        }
        if x.has("at") {
            let want = x.get("text").text().map(case_text);
            for p in x.get("at").items() {
                let k = p.int().unwrap_or(-1);
                match usize::try_from(k).ok().and_then(|i| values.get(i)) {
                    None => c.fail(format!("{what}: value {k} is outside its text")),
                    Some(got) => {
                        let got = String::from_utf8_lossy(got).into_owned();
                        if let Some(want) = &want {
                            if got != *want {
                                c.fail(format!("{what}[{k}]: text\n  got:  {got}\n  want: {want}"));
                            }
                        }
                    }
                }
            }
            return;
        }
    }
    if let Some(want) = x.get("text").text() {
        let want = case_text(want);
        if !f.is_text || first_text(&f.text) != want {
            let got = if f.is_text { first_text(&f.text) } else { "(no text)".to_owned() };
            c.fail(format!("{what}: text\n  got:  {got}\n  want: {want}"));
        }
    }
    for (key, neg) in [("contains", false), ("not_contains", true)] {
        if !x.has(key) {
            continue;
        }
        let joined: String = String::from_utf8_lossy(&f.text).replace('\0', "\n");
        for p in x.get(key).items() {
            let phrase = case_text(p.str_or("")); // (version 2: {case_dir} replaced)
            let has = f.is_text && joined.contains(&phrase);
            if has == neg {
                let shown: String = joined.chars().take(600).collect();
                c.fail(format!("{what}: the text {} \"{phrase}\": {shown}", if neg { "holds" } else { "lacks" }));
            }
        }
    }
    let Some(w) = view_of(c, &f, x, "", what) else { return };
    let (v, n) = (&w.v, w.v.len());
    if x.has("values") {
        let want = x.get("values").items();
        if want.len() != n {
            c.fail(format!("{what}: {n} elements, expected {}", want.len()));
        }
        for (i, (g, w)) in v.iter().zip(want).enumerate() {
            let w = number(w);
            if !close(*g, w, tol, rtol, absolute) {
                c.fail(format!("{what}[{i}] = {g:e}, expected {w:e} (tolerance {tol}, rtol {rtol}, sign-free {absolute})"));
            }
        }
    }
    if x.has("bits") {
        // version 2 `bits`: the selected elements' stored bytes (a complex output: its parts)
        let size = part_bytes(f.dtype);
        let words = x.get("bits").items();
        if words.len() != n {
            c.fail(format!("{what}: {n} elements, expected {} words", words.len()));
        }
        for (i, word) in words.iter().enumerate().take(n.min(w.idx.len())) {
            let at = w.idx[i];
            let ok = hex_word(word.str_or(""), size)
                .is_some_and(|want| f.raw.get(at * size..(at + 1) * size).is_some_and(|got| got == &want[..]));
            if !ok {
                c.fail(format!("{what}[{i}]: stored word differs from {}", word.str_or("?")));
            }
        }
    }
    for (key, differ) in [("same_as", false), ("differs_from", true)] {
        let Some(reference) = x.get(key).text() else { continue };
        if f.is_text && !x.has("ref_apply") && !x.has("at") {
            // a TEXT output against another: byte for byte
            let Some(g) = read_ref(c, reference) else { continue };
            let same = g.is_text && f.text == g.text;
            if same == differ {
                c.fail(format!("{what} {} {reference}", if differ { "is the same as" } else { "differs from" }));
            }
            continue;
        }
        let Some(o) = other_side(c, x, reference, what) else { continue };
        let mut same = o.v.len() == n || o.v.len() == 1 || n == 1;
        let (t, r) = if differ { (0.0, 0.0) } else { (tol, rtol) };
        for i in 0..n.max(o.v.len()) {
            if !same {
                break;
            }
            same = close(v[if n == 1 { 0 } else { i }], o.v[if o.v.len() == 1 { 0 } else { i }], t, r, absolute);
        }
        if same == differ {
            c.fail(format!("{what} {} {reference}", if differ { "is the same as" } else { "differs from" }));
        }
    }
    for (which, name) in ["less_than", "at_most", "ratio_to"].into_iter().enumerate() {
        // version 2 relations: less_than (<), at_most (<= + tolerance), ratio_to (got / other = ratio)
        let Some(reference) = x.get(name).text() else { continue };
        let Some(o) = other_side(c, x, reference, what) else { continue };
        if o.v.len() != n && o.v.len() != 1 && n != 1 {
            c.fail(format!("{what}: {n} elements against {reference}'s {}", o.v.len()));
            continue;
        }
        let ratio = number(x.get("ratio"));
        for i in 0..n.max(o.v.len()) {
            let (a, b) = (v[if n == 1 { 0 } else { i }], o.v[if o.v.len() == 1 { 0 } else { i }]);
            let good = match which {
                0 => a < b,
                1 => a <= b + tol,
                _ => (a / b - ratio).abs() <= tol + rtol * ratio.abs(),
            };
            if !good {
                c.fail(format!("{what}[{i}] = {a:e} is not {name} {reference} ({b:e})"));
                break;
            }
        }
    }
    if x.has("finite") {
        if let Some((i, e)) = v.iter().enumerate().find(|(_, e)| !e.is_finite()) {
            c.fail(format!("{what}[{i}] = {e} is not finite"));
        }
    }
    if x.has("nan") {
        if let Some((i, e)) = v.iter().enumerate().find(|(_, e)| !e.is_nan()) {
            c.fail(format!("{what}[{i}] = {e:e} is not NaN"));
        }
    }
    if !f.is_text && x.has("count") && Some(n as i64) != x.get("count").int() {
        c.fail(format!("{what}: {n} elements, expected {:?}", x.get("count").int()));
    }
    if x.has("distinct") {
        if let Some((i, j)) = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).find(|&(i, j)| v[i] == v[j]) {
            c.fail(format!("{what}[{i}] = {what}[{j}] = {:e}: not distinct", v[i]));
        }
    }
    if x.has("partition") {
        // the same grouping as the labels: equal here iff equal there (labels up to renaming)
        let labels: Vec<f64> = x.get("partition").items().iter().map(number).collect();
        if labels.len() != n {
            c.fail(format!("{what}: {n} elements, the partition {}", labels.len()));
        } else if let Some((a, b)) =
            (0..n).flat_map(|a| (a + 1..n).map(move |b| (a, b))).find(|&(a, b)| (v[a] == v[b]) != (labels[a] == labels[b]))
        {
            let word = |t: bool| if t { "together" } else { "apart" };
            c.fail(format!("{what}: elements {a} and {b} are {}, the partition has them {}", word(v[a] == v[b]), word(labels[a] == labels[b])));
        }
    }
    if x.has("range") {
        let r = x.get("range").items();
        let (lo, hi) = (r.first().map_or(0.0, number), r.get(1).map_or(0.0, number));
        if let Some((i, e)) = v.iter().enumerate().find(|(_, e)| !(**e >= lo && **e <= hi)) {
            c.fail(format!("{what}[{i}] = {e:e} is outside [{lo}, {hi}]"));
        }
    }
    if x.has("rows_sum") {
        let want = number(x.get("rows_sum"));
        let rows = if f.shape.len() == 2 && n == f.values.len() { f.shape[0].max(0) as usize } else { 1 };
        let cols = if rows > 0 && n > 0 { n / rows } else { 0 };
        for i in 0..rows {
            let sum: f64 = v[i * cols..(i + 1) * cols].iter().sum();
            // (a NaN sum is outside: the comparison held in a bool, clippy neg_cmp_op_on_partial_ord)
            let within = (sum - want).abs() <= tol + rtol * want.abs();
            if !within {
                c.fail(format!("{what} row {i} sums to {sum:e}, expected {want} (tolerance {tol}, rtol {rtol})"));
            }
        }
    }
    if let Some(dir) = x.get("monotone").text() {
        let up = dir == "up";
        if let Some(i) = (1..n).find(|&i| if up { v[i] < v[i - 1] } else { v[i] > v[i - 1] }) {
            c.fail(format!("{what} is not monotone {dir} at {i}"));
        }
    }
    for (key, negate) in [("in_set", false), ("not_in", true)] {
        // in_set: every element is one of these; not_in (version 2): none is
        if !x.has(key) {
            continue;
        }
        let set: Vec<f64> = x.get(key).items().iter().map(number).collect();
        if let Some((i, e)) = v.iter().enumerate().find(|(_, e)| set.iter().any(|s| close(**e, *s, tol, rtol, absolute)) == negate) {
            c.fail(format!("{what}[{i}] = {e:e} is {} the expected values", if negate { "one of" } else { "in none of" }));
        }
    }
}

// ---- the calls [mc_make, mc_method, mc_function, mc_take_states, mc_call] -------------------------------------------

/// The call's values as (key, Value); None: one this runner cannot pass (recorded, or c.skip).
fn values_of(c: &mut Case<'_>, call: &Node) -> Option<Vec<(String, Value)>> {
    let mut values = Vec::new();
    for v in call.get("values").items() {
        values.push((v.get("key").str_or("").to_owned(), call_value(c, v)?));
    }
    Some(values)
}

fn inputs_of(c: &mut Case<'_>, call: &Node) -> Option<Vec<Input>> {
    let mut inputs = Vec::new();
    for a in call.get("arrays").items() {
        inputs.push(input(c, a)?);
    }
    Some(inputs)
}

/// What one call did: Ok(slot) answered, Err(text) refused; None: the runner could not make it (recorded, or c.skip).
fn do_call(c: &mut Case<'_>, call: &Node, op: &str, name: &str, on: &str) -> Option<Result<Slot, String>> {
    fn refused<T>(e: Error) -> Result<T, String> {
        Err(e.text().to_owned())
    }
    let mut s = Slot { value: f64::NAN, ..Slot::default() };
    let result: Result<(), String> = match op {
        "method" => {
            let values = values_of(c, call)?;
            let inputs = inputs_of(c, call)?;
            let classes = call.get("classes").int().unwrap_or(0);
            if classes > 0 && !inputs.iter().any(|i| i.to == "y" && matches!(i.owned, Owned::I32(_))) {
                c.fail(format!("a fit stating the classes count {classes} without an int32 y (class codes)"));
                return None;
            }
            let answer = {
                // an X / y / weights of an element type View does not hold goes DESCRIBED (lane thin8-g1)
                let mut described: Vec<(usize, Described<'_>)> = Vec::new();
                for (k, i) in inputs.iter().enumerate() {
                    if matches!(i.to.as_str(), "x" | "y" | "weights") && !matches!(i.owned, Owned::Text(_)) && real_view(i).is_none() {
                        match block_ref(i) {
                            Ok(r) => described.push((k, Described::new(r))),
                            Err(e) => {
                                c.fail(format!("array {}: {}", i.key, e.text()));
                                return None;
                            }
                        }
                    }
                }
                let mut x = None;
                let mut y: Option<Target<'_>> = None;
                let mut options = Options::new();
                for (k, v) in values {
                    options = options.keyword(&k, v);
                }
                for (k, i) in inputs.iter().enumerate() {
                    if !matches!(i.to.as_str(), "x" | "y" | "weights") {
                        match block_ref(i) {
                            Ok(r) => options = options.array(&i.key, r),
                            Err(e) => {
                                c.fail(format!("array {}: {}", i.key, e.text()));
                                return None;
                            }
                        }
                        continue;
                    }
                    match (&i.owned, i.to.as_str()) {
                        // lane del-g1 (core12): a fit stating its classes COUNT (class codes, the C form) passes y as
                        // Target::codes (member_fit's `classes`, a named fit's "__classes__"; was SKIPPED)
                        (Owned::I32(codes), "y") if classes > 0 => {
                            // a rows x outputs codes y (several outputs, owed_core.classes_per_output_*_codes) keeps its
                            // columns (Target::codes_outputs; was one vector of every code: "y has 12 rows, X has 6")
                            y = Some(match i.shape.as_slice() {
                                [_, outputs] if *outputs > 1 => match Target::codes_outputs(codes, *outputs, classes as usize) {
                                    Ok(t) => t,
                                    Err(e) => {
                                        c.fail(format!("array {}: {}", i.key, e.text()));
                                        return None;
                                    }
                                },
                                _ => Target::codes(codes, classes as usize),
                            });
                            continue;
                        }
                        (Owned::Text(p), "y") => {
                            y = Some(Target::from(p));
                            continue;
                        }
                        (Owned::Text(p), "x") => {
                            x = Some(View::from(p)); // a TEXT X (lane thin9-g1: View from PackedText)
                            continue;
                        }
                        _ => {}
                    }
                    let view: View<'_> = match real_view(i) {
                        Some(Ok(v)) => v,
                        Some(Err(why)) => {
                            c.fail(format!("array {} ({}): {why}", i.key, i.to));
                            return None;
                        }
                        None => match described.iter().find(|(j, _)| *j == k) {
                            Some((_, d)) => View::from(d),
                            None => {
                                c.fail(format!("array {} ({}): no form to pass it in", i.key, i.to));
                                return None;
                            }
                        },
                    };
                    match i.to.as_str() {
                        "x" => x = Some(view),
                        "y" => y = Some(Target::from(view)),
                        _ => options = options.sample_weight(view),
                    }
                }
                let model = c.slot_mut(on).and_then(|s| s.model.as_mut())?;
                model.call_member(name, x, y, &options)
            };
            c.keep.push(inputs);
            match answer {
                Ok((outs, value)) => {
                    s.outs = Some(outs);
                    s.value = value;
                    Ok(())
                }
                Err(e) => refused(e),
            }
        }
        "function" => {
            // version 2 [mc_function]: the public function by its path, every array in the block as ranked; its
            // scalar outputs are outputs of their names
            let values = values_of(c, call)?;
            let inputs = inputs_of(c, call)?;
            let answer = {
                let mut views = Vec::with_capacity(inputs.len());
                for i in &inputs {
                    match block_ref(i) {
                        Ok(r) => views.push((i.key.as_str(), r)),
                        Err(e) => {
                            c.fail(format!("array {}: {}", i.key, e.text()));
                            return None;
                        }
                    }
                }
                let named: Vec<(&str, Value)> = values.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
                call_function(name, &views, &named)
            };
            c.keep.push(inputs);
            match answer {
                Ok(outs) => {
                    s.outs = Some(outs);
                    Ok(())
                }
                Err(e) => refused(e),
            }
        }
        "result" => {
            // version 2: a RESULT attribute through the crate's one RESULT reader (lane rust-offered; was
            // attribute_estimators, which refused every attribute that is not handle-valued: MultiOutputClassifier's
            // classes_, a layer's padding). States: field `name` one element per model (NaN: a handle is not public),
            // "family" their families; a value: its fields by the RESULT's names ("<a>.<b>" through a nested one)
            match c.model(on)?.attribute_result(name) {
                Ok(AttributeResult::Value(v)) => {
                    result_fields(name, "", &v, &mut s.fields);
                    Ok(())
                }
                Ok(r) => {
                    let models = r.into_estimators();
                    let families: Vec<i64> = models.iter().map(Estimator::family).collect();
                    s.fields.push((
                        name.to_owned(),
                        Field {
                            dtype: sys::MOJOLEARN_DTYPE_ESTIMATOR,
                            shape: vec![models.len() as i64],
                            values: vec![f64::NAN; models.len()],
                            ..Field::default()
                        },
                    ));
                    s.fields.push((
                        "family".to_owned(),
                        Field {
                            dtype: sys::MOJOLEARN_DTYPE_I64,
                            shape: vec![families.len() as i64],
                            values: families.iter().map(|&f| f as f64).collect(),
                            raw: families.iter().flat_map(|f| f.to_ne_bytes()).collect(),
                            ..Field::default()
                        },
                    ));
                    s.taken.insert(name.to_owned(), models.into_iter().map(Some).collect());
                    Ok(())
                }
                Err(e) => refused(e),
            }
        }
        "attribute" => {
            let model = c.model(on)?;
            match model.attribute_stored(name) {
                Ok(o) => {
                    let mut f = match &o {
                        Some(out) => output_field(out),
                        None => Field { dtype: sys::MOJOLEARN_DTYPE_NONE, none: true, ..Field::default() },
                    };
                    if o.is_some() && !f.is_text {
                        match model.attribute_shape(name) {
                            Ok(shape) => f.shape = shape.iter().map(|&e| e as i64).collect(),
                            Err(e) => return Some(refused(e)),
                        }
                    }
                    if f.is_text {
                        f.shape.clear(); // (a TEXT attribute: rank 0, as the C reads it)
                    }
                    s.fields.push((name.to_owned(), f));
                    Ok(())
                }
                Err(e) => refused(e),
            }
        }
        "digest" | "training_digest" => {
            let model = c.model(on)?;
            match if op == "digest" { model.digest() } else { model.training_digest() } {
                Ok(d) => {
                    s.fields.push(("digest".to_owned(), text_field(&d)));
                    Ok(())
                }
                Err(e) => refused(e),
            }
        }
        "get_param" => match c.model(on)?.get_param(name) {
            // version 2: get_params()[key] as the C's five fields, by the ParamValue's form
            Ok(p) => {
                let (kind, number, integer, text) = match &p {
                    ParamValue::None => (sys::MOJOLEARN_VALUE_NONE, 0.0, 0, String::new()),
                    ParamValue::Int(i) => (sys::MOJOLEARN_VALUE_INT, *i as f64, *i, String::new()),
                    ParamValue::Float(f) => (sys::MOJOLEARN_VALUE_FLOAT, *f, 0, String::new()),
                    ParamValue::Bool(b) => (sys::MOJOLEARN_VALUE_BOOL, f64::from(u8::from(*b)), i64::from(*b), String::new()),
                    ParamValue::Text(t) => (sys::MOJOLEARN_VALUE_TEXT, 0.0, 0, t.clone()),
                    ParamValue::Estimator(_) => (sys::MOJOLEARN_VALUE_ESTIMATOR, 0.0, 0, String::new()),
                    ParamValue::Numbers(v) => (sys::MOJOLEARN_VALUE_NUMBERS, 0.0, v.len() as i64, String::new()),
                    ParamValue::Array { data, .. } => (sys::MOJOLEARN_VALUE_ARRAY, 0.0, data.len() as i64, String::new()),
                    ParamValue::Dict(_) => (sys::MOJOLEARN_VALUE_DICT, 0.0, 0, String::new()),
                    ParamValue::EstimatorList { items, .. } => (sys::MOJOLEARN_VALUE_ESTIMATOR_LIST, 0.0, items.len() as i64, String::new()),
                    ParamValue::Integers { data, .. } => (sys::MOJOLEARN_VALUE_INTEGERS, 0.0, data.len() as i64, String::new()),
                    ParamValue::Texts(t) => (sys::MOJOLEARN_VALUE_TEXTS, 0.0, t.len() as i64, String::new()),
                    ParamValue::DateTimes(_) => (sys::MOJOLEARN_VALUE_DATETIMES, 0.0, 0, String::new()),
                    ParamValue::Tree(_) => (sys::MOJOLEARN_VALUE_TREE, 0.0, 0, String::new()),
                    ParamValue::Other { kind, count } => (*kind, 0.0, *count, String::new()),
                };
                s.fields.push(("kind".to_owned(), scalar_field(kind as f64)));
                s.fields.push(("number".to_owned(), scalar_field(number)));
                s.fields.push(("integer".to_owned(), scalar_field(integer as f64)));
                s.fields.push(("handle".to_owned(), scalar_field(0.0)));
                s.fields.push(("text".to_owned(), text_field(&text)));
                Ok(())
            }
            Err(e) => refused(e),
        },
        "save" => match c.model(on)?.save_bytes().and_then(|b| Estimator::model_format(&b).map(|f| (b, f))) {
            Ok((bytes, format)) => {
                s.fields.push(("format".to_owned(), text_field(&format)));
                s.fields.push(("length".to_owned(), scalar_field(bytes.len() as f64)));
                s.bytes = Some(bytes);
                Ok(())
            }
            Err(e) => refused(e),
        },
        "load" => {
            let Some(bytes) = c.slot(on).and_then(|b| b.bytes.clone()) else {
                c.fail(format!("load {on}: no saved bytes (the save refused, or never made)"));
                return None;
            };
            match Estimator::load_any(&bytes, None) {
                Ok(m) => {
                    s.model = Some(m);
                    Ok(())
                }
                Err(e) => refused(e),
            }
        }
        "make" => {
            // a ctor ("SCVI.load") is of the class the core answers; a framework make through Estimator::from_framework
            let p = construct(c, call.get("construct"))?;
            let fw = call.get("framework");
            let made = if call.has("framework") {
                Estimator::from_framework(fw.get("framework").str_or(""), fw.get("model").str_or(""), fw.get("mode").str_or(""), &p)
            } else {
                Estimator::new(name, &p)
            };
            match made {
                Ok(m) => {
                    s.model = Some(m);
                    Ok(())
                }
                Err(e) => refused(e),
            }
        }
        "clone" => match c.model(on)?.clone_unfitted() {
            Ok(m) => {
                s.model = Some(m);
                Ok(())
            }
            Err(e) => refused(e),
        },
        "set_params" => {
            let mut p = Params::new();
            for (k, v) in values_of(c, call)? {
                p.set(&k, v);
            }
            match c.slot_mut(on)?.model.as_mut()?.set_params(&p) {
                Ok(()) => Ok(()),
                Err(e) => refused(e),
            }
        }
        // ---- lane adopt-rust-mojo: the core-forms words [member_cases_run.h: present, get_params, closed,
        // items_refuse, state_save, state_load, attribute_cm], each through the crate's public API ----
        "present" => match c.model(on)?.present(name) {
            // B1: the attribute's answer whole (one RESULT); a value's fields by the RESULT's names as the `result`
            // call reads them; states as their count (a handle is not public)
            Ok(AttributeResult::Value(v)) => {
                result_fields(name, "", &v, &mut s.fields);
                Ok(())
            }
            Ok(r) => {
                let models = r.into_estimators();
                s.fields.push((
                    name.to_owned(),
                    Field { dtype: sys::MOJOLEARN_DTYPE_ESTIMATOR, shape: vec![models.len() as i64],
                            values: vec![f64::NAN; models.len()], ..Field::default() },
                ));
                s.taken.insert(name.to_owned(), models.into_iter().map(Some).collect());
                Ok(())
            }
            Err(e) => refused(e),
        },
        "get_params" => match c.model(on)?.get_params(name == "deep") {
            // B4: get_params(deep) whole (one RESULT): its keys as the answer's outputs
            Ok(outs) => {
                s.outs = Some(outs);
                Ok(())
            }
            Err(e) => refused(e),
        },
        "closed" => {
            // B8b: the class's closed words, classed by the core (Estimator::closed_error): kind, message, text
            let class = c.model(on)?.name().to_owned();
            let e = Estimator::closed_error(&class);
            s.fields.push(("kind".to_owned(), text_field(e.kind().as_str())));
            s.fields.push(("message".to_owned(), text_field(e.text())));
            s.fields.push(("text".to_owned(), text_field(e.text())));
            Ok(())
        }
        "items_refuse" => match c.model(on)?.attribute_items(name) {
            // R13: a list's count, else the core's refusal in its words
            Ok(n) => {
                s.fields.push(("items".to_owned(), scalar_field(n as f64)));
                Ok(())
            }
            Err(e) => refused(e),
        },
        "state_save" => {
            // R15: the state blob (to_saved_state's bytes: the core's blob alone) and the class the CORE reads from it
            // (SavedState::from_bytes, mojolearn_state_class)
            let saved = c.model(on)?.to_saved_state().and_then(|st| st.to_bytes());
            match saved.and_then(|bytes| SavedState::from_bytes(&bytes).map(|st| (st.estimator().to_owned(), bytes))) {
                Ok((class, bytes)) => {
                    s.fields.push(("class".to_owned(), text_field(&class)));
                    s.fields.push(("length".to_owned(), scalar_field(bytes.len() as f64)));
                    s.bytes = Some(bytes);
                    Ok(())
                }
                Err(e) => refused(e),
            }
        }
        "state_load" => {
            // R15: a state from an earlier state_save's blob, NO class expected (the blob carries its own)
            let Some(bytes) = c.slot(on).and_then(|b| b.bytes.clone()) else {
                c.fail(format!("state_load {on}: no saved blob (the state_save refused, or never made)"));
                return None;
            };
            match SavedState::from_bytes(&bytes).and_then(|st| st.restore()) {
                Ok(m) => {
                    s.model = Some(m);
                    Ok(())
                }
                Err(e) => refused(e),
            }
        }
        "attribute_cm" => match c.model(on)?.attribute_in(name, Layout::ColumnMajor) {
            // B6: the attribute read COLUMN-MAJOR at its full rank (Estimator::attribute_in), turned back to row-major
            // HERE, so `same_as` against the row-major read holds only if the core wrote the exact column-major order
            Ok(a) => {
                let ext: Vec<usize> = a.shape().to_vec();
                let cm = match a.data() {
                    ArrayData::F64(v) => v.clone(),
                    _ => Vec::new(),
                };
                let n: usize = ext.iter().product();
                let mut rm = vec![0.0f64; n];
                for (q, slot) in rm.iter_mut().enumerate() {
                    // row-major element q: its coordinates (last axis fastest), then its column-major index
                    let (mut rest, mut at, mut step) = (q, 0usize, 1usize);
                    let mut coord = vec![0usize; ext.len()];
                    for ax in (0..ext.len()).rev() {
                        coord[ax] = rest % ext[ax].max(1);
                        rest /= ext[ax].max(1);
                    }
                    for ax in 0..ext.len() {
                        at += coord[ax] * step;
                        step *= ext[ax];
                    }
                    *slot = cm.get(at).copied().unwrap_or(f64::NAN);
                }
                s.fields.push((
                    name.to_owned(),
                    Field {
                        dtype: sys::MOJOLEARN_DTYPE_F64,
                        shape: ext.iter().map(|&e| e as i64).collect(),
                        raw: rm.iter().flat_map(|x| x.to_ne_bytes()).collect(),
                        values: rm,
                        ..Field::default()
                    },
                ));
                Ok(())
            }
            Err(e) => refused(e),
        },
        other => {
            c.fail(format!("an op {other} this runner does not know"));
            return None;
        }
    };
    Some(result.map(|()| s))
}

/// version 2 `states` [mc_take_states]: each {of, at, as} of the answer (slot `sname`) taken as a state of the case:
/// a function's States output (Outputs::take_estimators, once) or a `result` call's models, by index; else (family,
/// handle) words, adopted by Estimator::from_raw.
fn take_states(c: &mut Case<'_>, sname: &str, list: &Node) {
    for e in list.items() {
        let (of, as_) = (e.get("of").str_or(""), e.get("as").str_or(""));
        let at = e.get("at").usize();
        let taken: Result<Option<Estimator>, String> = (|| {
            let slot = c.slot_mut(sname).ok_or_else(|| format!("states: {sname} is no answer of this case"))?;
            if !slot.taken.contains_key(of) {
                if let Some(FunctionOutput::States(_)) = slot.outs.as_ref().and_then(|o| o.get(of)) {
                    let models = slot.outs.as_ref().map(|o| o.take_estimators(of)).transpose().map_err(|e| e.text().to_owned())?;
                    slot.taken.insert(of.to_owned(), models.unwrap_or_default());
                }
            }
            match slot.taken.get_mut(of) {
                Some(models) => Ok(models.get_mut(at).and_then(Option::take)),
                None => Err(String::new()),
            }
        })();
        let taken = match taken {
            // (family, handle) words [mc_take_states]: handle of[at] with family family[at], else of's int64 pairs;
            // adopted with Estimator::from_raw (lane thin9-g1: was SKIPPED)
            Err(why) if why.is_empty() => {
                let Some(f) = read(c, sname, of) else { continue };
                let fam = read_as(c, sname, "family", true);
                let (family, state) = match &fam {
                    Some(fam) if at < f.values.len() && at < fam.values.len() => (word(fam, at), word(&f, at)),
                    None if 2 * at + 1 < f.values.len() => (word(&f, 2 * at), word(&f, 2 * at + 1)),
                    // a function's scalar state handle (lm_corpus.prepare's corpus, check_cv's cv: the schema's
                    // handle_of; the dynamic call_function has no forms and answers it as one word, its family not
                    // answered): the handle alone, its family that of its class, as the C runner's mc_take_states
                    None if at == 0 && f.values.len() == 1 && word(&f, 0) != 0 => {
                        let state = word(&f, 0);
                        match family_of_state(state) {
                            Some(family) => (family, state),
                            None => {
                                c.fail(format!("states: {of} = {state} is not a live state handle (no class)"));
                                continue;
                            }
                        }
                    }
                    _ => (-1, 0),
                };
                if state == 0 {
                    Ok(None)
                } else {
                    // SAFETY: a state the call answered as new (the case names it once; nothing else owns it).
                    unsafe { Estimator::from_raw(family, state) }.map(Some).map_err(|e| e.text().to_owned())
                }
            }
            other => other,
        };
        match taken {
            Ok(Some(m)) => c.slots.push((as_.to_owned(), Slot { model: Some(m), value: f64::NAN, ..Slot::default() })),
            Ok(None) => c.fail(format!("states: {of} holds no state at {at}")),
            Err(why) => c.fail(why),
        }
    }
}

fn run_call(c: &mut Case<'_>, call: &Node) {
    let (op, name) = (call.get("op").str_or(""), call.get("name").str_or(""));
    let (on, as_) = (call.get("on").str_or(""), call.get("as").str_or(""));
    op.clone_into(&mut c.op);
    // (lane adopt-rust-mojo: state_load's `on` names a blob, not a state)
    if !matches!(op, "make" | "load" | "function" | "state_load") && c.model(on).is_none() {
        c.fail(format!("on {on}: no such state (refused, or never made)"));
        return;
    }
    let Some(answer) = do_call(c, call, op, name, on) else { return };
    let mut refusal = refusal_here(c, call.get("refusal"));
    if refusal.is_some_and(or_served) && answer.is_ok() {
        refusal = None; // version 2: served, so checked
    }
    if let Some(r) = refusal {
        check_refusal(c, answer.err(), r);
        return;
    }
    match answer {
        Err(got) => c.fail(format!("{} refused: {got}", if name.is_empty() { op } else { name })),
        Ok(slot) => {
            // (unnamed: kept under "", read by its expectations below, freed at the end)
            c.slots.push((as_.to_owned(), slot));
            for x in call.get("expect").items() {
                expect(c, as_, x);
            }
            if call.has("states") {
                take_states(c, as_, call.get("states")); // version 2
            }
        }
    }
}

/// The version-2 words this runner implements [mc_word_known] (tools/ops/conformance_cases.py V2_WORDS: every one;
/// `framework` and `ctor` included)
const WORDS: [&str; 52] = [
    "ref", "refs", "dict", "array_value", "vector", "construct_lists", "from", "bits", "fill", "reshape", "function",
    "result", "states", "training_digest", "get_param", "framework", "ctor", "make_only", "at", "row", "col", "apply",
    "nan", "absent", "count", "partition", "distinct", "not_in", "less_than", "at_most", "ratio_to", "shape_any",
    "ref_at", "ref_row", "ref_col", "ref_apply", "ref_scale", "ref_shift", "ref_plus", "ref_minus", "case_dir_expect",
    "or_served", "contains_all", "hex",
    // lane adopt-rust-mojo: the core-forms words of src/capi/tests/member_cases_core_forms.json (was SKIPPED, audit
    // core-forms' CORE_FORMS_PENDING, deleted); `named_fit` needs nothing more: call_member reads every fit's RESULT
    "present", "get_params", "closed", "items_refuse", "state_save", "state_load", "attribute_cm", "named_fit",
];

// [mc_files]: the case's files under {case_dir} (version 2 `hex`: its bytes)
fn write_files(c: &mut Case<'_>, files: &Node) -> bool {
    for f in files.items() {
        let path = format!("{}/{}", case_dir(), f.get("name").str_or(""));
        let bytes: Vec<u8> = match f.get("hex").text() {
            Some(hex) => hex
                .as_bytes()
                .chunks_exact(2)
                .map(|p| (hex_digit(p[0]).unwrap_or(0) * 16 + hex_digit(p[1]).unwrap_or(0)) as u8)
                .collect(),
            None => f.get("text").str_or("").as_bytes().to_vec(),
        };
        if let Err(e) = std::fs::write(&path, bytes) {
            c.fail(format!("the case's file {path} could not be written: {e}"));
            return false;
        }
    }
    true
}

// [mc_run_case]: one M record; its failures appended; Err(reason): SKIPPED
fn run_case(r: &Node, col: &mojolearn::Column, failures: &mut Vec<String>) -> Result<(), String> {
    let mut c = Case {
        keep: Vec::new(),
        slots: Vec::new(),
        lane: r.get("lane").str_or("?").to_owned(),
        name: r.get("name").str_or("?").to_owned(),
        call: -1,
        op: "make".to_owned(),
        col,
        failures: Vec::new(),
        skip: None,
    };
    let skipped = |c: &Case<'_>, why: String| Err(format!("SKIPPED member case {}.{}: {why}", c.lane, c.name));
    let outcome = (|| {
        match column_matches(r.get("column").str_or(""), col) {
            None => {
                c.fail(format!("a column word {} this runner does not know", r.get("column").str_or("")));
                return Ok(());
            }
            Some(false) => {
                conf_not_replayed(); // (of another column: not replayed, the one comparable unit)
                return Ok(());
            }
            Some(true) => {}
        }
        // version 2: every word the case uses must be one this runner implements (a partly updated runner never passes
        // a case by ignoring a key)
        for w in r.get("words").items() {
            if !WORDS.contains(&w.str_or("")) {
                c.fail(format!("a word this runner does not implement: {}", w.str_or("?")));
                return Ok(());
            }
        }
        if !write_files(&mut c, r.get("files")) {
            return Ok(());
        }
        if let Some(est) = r.get("estimator").text() {
            // (lane del-g1, core12: a ctor make ("SCVI.load") is of the class the core answers, as every make: the skip
            // of a dotted name is deleted)
            let Some(p) = construct(&mut c, r.get("construct")) else {
                return c.skip.take().map_or(Ok(()), |why| skipped(&c, why));
            };
            let made = Estimator::new(est, &p);
            let mut refusal = refusal_here(&c, r.get("refusal"));
            if refusal.is_some_and(or_served) && made.is_ok() {
                refusal = None; // version 2
            }
            if let Some(refusal) = refusal {
                check_refusal(&mut c, made.err().map(|e| e.text().to_owned()), refusal);
                return Ok(());
            }
            match made {
                Ok(m) => c.slots.push(("$self".to_owned(), Slot { model: Some(m), value: f64::NAN, ..Slot::default() })),
                Err(e) => {
                    c.fail(format!("{est} refused: {}", e.text()));
                    return Ok(());
                }
            }
        }
        for (k, call) in r.get("calls").items().iter().enumerate() {
            c.call = k as i64;
            run_call(&mut c, call);
            if let Some(why) = c.skip.take() {
                return skipped(&c, why);
            }
        }
        Ok(())
    })();
    failures.append(&mut c.failures);
    // every model first, then the inputs (Case's field order drops `keep` last)
    c.slots.clear();
    outcome
}

/// Every M record, each its own case, over every core (`each`); a case of another column is not replayed; a SKIPPED
/// case is printed with its reason, never counted as a pass.
#[test]
fn the_member_cases() {
    let col = column().expect("the library's column");
    let skips = std::sync::Mutex::new(Vec::new());
    let failures = each(&cases().member_cases, Some("M"), |r, out| {
        if let Err(why) = run_case(r, &col, out) {
            conf_not_replayed(); // (SKIPPED or of another column: no replay of the one comparable unit)
            skips.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(why);
        }
    });
    for why in skips.into_inner().unwrap_or_default() {
        println!("{why}");
    }
    report(failures);
}
