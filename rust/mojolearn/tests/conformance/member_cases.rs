// SPDX-License-Identifier: Apache-2.0
//
// THE MEMBER CASE INTERPRETER of the Rust runner (lane mrun-g1, 2026-12-09; the form: docs/plans/CONFORMANCE_MEMBER_CASES.md;
// the records: tools/ops/conformance_cases.py `member_records`; THE REFERENCE: src/capi/tests/member_cases_run.h, whose
// function each piece names in brackets). A module of tests/conformance.rs (its Node, case_value, value, stated_float,
// repository_text, each). Each M record is ONE CASE replayed through the crate's PUBLIC API: the case's estimator made
// by name (Estimator::new), then each call in order: a method by its Python name (Estimator::call_member: X, y,
// Options' keywords, sample weight and Options::array for the arrays its block takes), an attribute
// (attribute_stored, attribute_shape), a save (save, Estimator::model_format), a load (Estimator::load_any), a make, a
// clone (clone_unfitted), set_params, a digest (digest). After each call the refusal that applies on this library's
// column, else every expectation that applies. NO per-case code.
//
// Every expectation word of the C interpreter is implemented with its meaning. SKIPPED (by name, never passed): a case
// whose X is of an element type the crate's View does not take (U8, U32, I8, BF16, complex, BOOL, TEXT: View holds
// f32 / f64 / i32 / i64 only), a block array of BF16 (no ArrayElement for it), and a fit stating a classes word other
// than the core's label encoding (0 / -1: the crate's fit passes MOJOLEARN_CLASSES_GIVEN).
//
// OWNERSHIP: every model of a case is dropped (freed) at the case's end, BEFORE the input buffers it may borrow (the
// header's BORROWED INPUTS rule: the slots are cleared first, then `keep`, declared after them, drops; a moved Vec
// keeps its heap buffer).
// A failing check names the case (lane.name), the call index and its op.
//
// PARALLEL PLAN: the cases are independent units, run over every core by `each` (MOJOLEARN_TEST_WORKERS caps them); the
// core's process lock serializes the calls of a kind that is not free-threaded. Each case's files have unique names.

use super::*;
use mojolearn_sys as sys;

/// One output read as data [mc_field].
#[derive(Clone, Default)]
struct Field {
    dtype: i64,
    shape: Vec<i64>,
    values: Vec<f64>,
    text: Vec<u8>,
    is_text: bool,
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
}

// [mc_column_matches]: Some(true) this column, Some(false) another, None a word this runner does not know
fn column_matches(word: &str, col: &mojolearn::Column) -> Option<bool> {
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

// ---- data [mc_element, mc_field_values] -----------------------------------------------------------------------------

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
        sys::MOJOLEARN_DTYPE_I64 => i64::from_ne_bytes(at(8)) as f64,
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
    let size = match dtype {
        sys::MOJOLEARN_DTYPE_U8 | sys::MOJOLEARN_DTYPE_I8 | sys::MOJOLEARN_DTYPE_BOOL => 1,
        sys::MOJOLEARN_DTYPE_F16 | sys::MOJOLEARN_DTYPE_BF16 => 2,
        sys::MOJOLEARN_DTYPE_F32 | sys::MOJOLEARN_DTYPE_I32 | sys::MOJOLEARN_DTYPE_U32 | sys::MOJOLEARN_DTYPE_C64 => 4,
        _ => 8,
    };
    let values = (0..raw.len() / size).map(|i| element(&raw, dtype, i)).collect();
    Field { dtype, shape: a.shape().iter().map(|&e| e as i64).collect(), values, ..Field::default() }
}

fn scalar_field(v: f64) -> Field {
    Field { dtype: sys::MOJOLEARN_DTYPE_F64, values: vec![v], source: Some(FunctionOutput::Scalar(v)), ..Field::default() }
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
        // None and every container: no element (a container's leaves are read by their dotted names)
        _ => Field { dtype: -1, ..Field::default() },
    };
    f.source = Some(o.clone());
    f
}

/// Output `name` of a method's answer: a dotted name walks the nested value (a mapping by key, a list by index).
fn named_output<'o>(outs: &'o Outputs, name: &str) -> Option<&'o FunctionOutput> {
    let mut parts = name.split('.');
    let mut at = outs.get(parts.next()?)?;
    for p in parts {
        at = match at {
            FunctionOutput::Map(m) => m.get(p)?,
            FunctionOutput::List(items) | FunctionOutput::Tuple(items) => items.get(p.parse::<usize>().ok()?)?,
            _ => return None,
        };
    }
    Some(at)
}

// [mc_read]: output `name` of slot `sname` ("" its one output)
fn read(c: &mut Case<'_>, sname: &str, name: &str) -> Option<Field> {
    let Some(s) = c.slot(sname) else {
        c.fail(format!("{sname}: no earlier result (refused, or never made)"));
        return None;
    };
    if let Some(outs) = &s.outs {
        let mut name = name.to_owned();
        if name.is_empty() {
            match outs.len() {
                0 => return Some(scalar_field(s.value)),
                1 => name = outs.iter().next().map(|(k, _)| k.to_owned()).unwrap_or_default(),
                n => {
                    c.fail(format!("{sname} answers {n} outputs: the expectation names one (of)"));
                    return None;
                }
            }
        }
        if let Some(o) = named_output(outs, &name) {
            return Some(output_field(o));
        }
        if name == "value" {
            return Some(scalar_field(s.value));
        }
        c.fail(format!("no output {name}"));
        return None;
    }
    let found = s.fields.iter().find(|(k, _)| name.is_empty() || k == name).map(|(_, f)| f.clone());
    if found.is_none() {
        c.fail(format!("{sname} holds no output {}", if name.is_empty() { "(its one)" } else { name }));
    }
    found
}

// [mc_read_ref]: "$k" or "$k.field"
fn read_ref(c: &mut Case<'_>, reference: &str) -> Option<Field> {
    let (head, field) = reference.split_once('.').unwrap_or((reference, ""));
    read(c, head, field)
}

// ---- inputs [mc_values, mc_arrays] ------------------------------------------------------------------------------------

fn call_value(c: &mut Case<'_>, v: &Node) -> Option<Value> {
    let items = |k: &str| v.get(k).items().to_vec();
    Some(match v.get("kind").str_or("") {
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
            match c.slot(reference).and_then(|s| s.model.as_ref()) {
                Some(m) => Value::from(m),
                None => {
                    c.fail(format!("value {}: {reference} is no state of this case", v.get("key").str_or("")));
                    return None;
                }
            }
        }
        kind => {
            c.fail(format!("a value of kind {kind} this runner does not know"));
            return None;
        }
    })
}

/// A record array {key, to, dtype, shape, data, ref} as an owned buffer; Err(skip reason) for a form the crate has no
/// input for; None: a failure (recorded).
fn input(c: &mut Case<'_>, a: &Node) -> Option<Result<Input, String>> {
    let key = a.get("key").str_or("").to_owned();
    let to = a.get("to").str_or("").to_owned();
    let reference = a.get("ref").str_or("");
    if !reference.is_empty() {
        let f = read_ref(c, reference)?;
        let shape: Vec<usize> = f.shape.iter().map(|&e| e as usize).collect();
        let owned = match f.source {
            Some(FunctionOutput::Array(nd)) => Owned::Nd(nd),
            Some(FunctionOutput::Texts(t)) => match PackedText::new(&t) {
                Ok(p) => Owned::Text(p),
                Err(e) => return Some(Err(format!("a text output passed on: {}", e.text()))),
            },
            Some(FunctionOutput::Scalar(v)) => Owned::F64(vec![v]),
            _ => return Some(Err(format!("{reference}: an output of no array form passed as an array"))),
        };
        return Some(Ok(Input { key, to, shape, owned }));
    }
    let shape: Vec<usize> = a.get("shape").items().iter().map(Node::usize).collect();
    let data = a.get("data").items();
    let ints = || data.iter().map(|x| x.int().unwrap_or_else(|| number(x) as i64));
    let floats = || data.iter().map(number);
    let pairs = |v: Vec<f64>| v.chunks(2).map(|p| [p[0], p.get(1).copied().unwrap_or(0.0)]).collect::<Vec<[f64; 2]>>();
    let owned = match a.get("dtype").str_or("") {
        "F32" => Owned::F32(floats().map(|x| x as f32).collect()),
        "F64" => Owned::F64(floats().collect()),
        "I32" => Owned::I32(ints().map(|x| x as i32).collect()),
        "I64" => Owned::I64(ints().collect()),
        "U8" => Owned::U8(ints().map(|x| x as u8).collect()),
        "U32" => Owned::U32(ints().map(|x| x as u32).collect()),
        "I8" => Owned::I8(ints().map(|x| x as i8).collect()),
        "BOOL" => Owned::Bool(ints().map(|x| x != 0).collect()),
        "C64" => Owned::C64(pairs(floats().collect()).iter().map(|p| [p[0] as f32, p[1] as f32]).collect()),
        "C128" => Owned::C128(pairs(floats().collect())),
        "TEXT" => {
            let texts: Vec<&str> = data.iter().map(|x| x.str_or("")).collect();
            match PackedText::new(&texts) {
                Ok(p) => Owned::Text(p),
                Err(e) => return Some(Err(format!("a TEXT array: {}", e.text()))),
            }
        }
        "BF16" => return Some(Err(format!("array {key} of dtype BF16: the crate has no BF16 element type"))),
        other => {
            c.fail(format!("array {key}: a dtype {other} this runner does not know"));
            return None;
        }
    };
    Some(Ok(Input { key, to, shape, owned }))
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
        Owned::Bool(v) => ArrayRef::bools(v, &i.shape),
        Owned::Text(p) => Ok(ArrayRef::from(p)),
        Owned::Nd(nd) => Ok(nd.as_array_ref()),
    }
}

/// The array as X / y / the weights (rank 1 a vector, rank 2 rows x cols, rank 3 a sequence batch); Err: an element
/// type View does not take (the case is SKIPPED with it).
fn view_of(i: &Input) -> Result<View<'_>, String> {
    fn shaped<'a, T: mojolearn::Element>(d: &'a [T], s: &[usize]) -> Result<View<'a>, String> {
        let r = match s.len() {
            0 | 1 => Ok(MatrixView::vector(d).into()),
            2 => MatrixView::new(d, s[0], s[1]).map(View::from),
            3 => View::sequences(d, s[0], s[1], s[2]),
            n => return Err(format!("an X of rank {n}")),
        };
        r.map_err(|e| e.text().to_owned())
    }
    let nd_shape: Vec<usize>;
    let (shape, data): (&[usize], Option<&ArrayData>) = match &i.owned {
        Owned::Nd(nd) => {
            nd_shape = nd.shape().to_vec();
            (&nd_shape, Some(nd.data()))
        }
        _ => (&i.shape, None),
    };
    match (&i.owned, data) {
        (Owned::F32(v), _) | (_, Some(ArrayData::F32(v))) => shaped(v, shape),
        (Owned::F64(v), _) | (_, Some(ArrayData::F64(v))) => shaped(v, shape),
        (Owned::I32(v), _) | (_, Some(ArrayData::I32(v))) => shaped(v, shape),
        (Owned::I64(v), _) | (_, Some(ArrayData::I64(v))) => shaped(v, shape),
        _ => Err(format!("array {} ({}): the crate's View takes f32 / f64 / i32 / i64 elements only", i.key, i.to)),
    }
}

// ---- refusals and expectations [mc_refusal_here, mc_check_refusal, mc_close, mc_expect] ----------------------------

fn refusal_here<'n>(c: &Case<'_>, list: &'n Node) -> Option<&'n Node> {
    list.items().iter().find(|r| column_matches(r.get("column").str_or(""), c.col) == Some(true))
}

fn check_refusal(c: &mut Case<'_>, got: Option<String>, r: &Node) {
    let (how, want) = (r.get("match").str_or(""), r.get("text").str_or(""));
    let Some(got) = got else {
        c.fail(format!("was not refused (expected {how} \"{want}\")"));
        return;
    };
    let good = match how {
        "text" => got == want,
        "prefix" => got.starts_with(want),
        "contains" => got.contains(want),
        "not_contains" => !got.is_empty() && !got.contains(want),
        "any" => !got.is_empty(),
        _ => false,
    };
    if !good {
        c.fail(format!("refused with\n  got:  {got}\n  want ({how}): {want}"));
    }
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

fn dtype_of_word(word: &str) -> Option<i64> {
    if word == "BOOL" {
        return Some(sys::MOJOLEARN_DTYPE_BOOL);
    }
    dtype_word(word)
}

fn first_text(t: &[u8]) -> String {
    String::from_utf8_lossy(t.split(|&b| b == 0).next().unwrap_or(&[])).into_owned()
}

fn expect(c: &mut Case<'_>, sname: &str, x: &Node) {
    if column_matches(x.get("column").str_or(""), c.col) != Some(true) {
        return;
    }
    let of = x.get("of").str_or("");
    let (tol, rtol) = (number(x.get("tolerance")), number(x.get("rtol")));
    let absolute = matches!(x.get("abs"), Node::Bool(true));
    let what = if of.is_empty() { "its output" } else { of };
    let Some(f) = read(c, sname, of) else { return };
    if x.has("dtype") && Some(f.dtype) != dtype_of_word(x.get("dtype").str_or("")) {
        c.fail(format!("{what}: dtype {}, expected {}", f.dtype, x.get("dtype").str_or("")));
    }
    if x.has("shape") {
        let want: Vec<i64> = x.get("shape").items().iter().map(|e| e.int().unwrap_or(-1)).collect();
        if want != f.shape {
            c.fail(format!("{what}: shape {:?} differs from the expected shape {want:?}", f.shape));
        }
    }
    if let Some(want) = x.get("text").text() {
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
            let phrase = p.str_or("");
            let has = f.is_text && joined.contains(phrase);
            if has == neg {
                let shown: String = joined.chars().take(600).collect();
                c.fail(format!("{what}: the text {} \"{phrase}\": {shown}", if neg { "holds" } else { "lacks" }));
            }
        }
    }
    if x.has("values") {
        let want = x.get("values").items();
        if want.len() != f.values.len() {
            c.fail(format!("{what}: {} elements, expected {}", f.values.len(), want.len()));
        }
        for (i, (g, w)) in f.values.iter().zip(want).enumerate() {
            let w = number(w);
            if !close(*g, w, tol, rtol, absolute) {
                c.fail(format!("{what}[{i}] = {g:e}, expected {w:e} (tolerance {tol}, rtol {rtol}, sign-free {absolute})"));
            }
        }
    }
    for (key, differ) in [("same_as", false), ("differs_from", true)] {
        let Some(reference) = x.get(key).text() else { continue };
        let Some(g) = read_ref(c, reference) else { continue };
        let mut same = g.values.len() == f.values.len() && g.is_text == f.is_text;
        if same && f.is_text {
            same = f.text == g.text;
        }
        if same && !f.is_text {
            let (t, r) = if differ { (0.0, 0.0) } else { (tol, rtol) };
            same = f.values.iter().zip(&g.values).all(|(a, b)| close(*a, *b, t, r, absolute));
        }
        if same == differ {
            c.fail(format!("{what} {} {reference}", if differ { "is the same as" } else { "differs from" }));
        }
    }
    if x.has("finite") {
        if let Some((i, v)) = f.values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            c.fail(format!("{what}[{i}] = {v} is not finite"));
        }
    }
    if x.has("range") {
        let r = x.get("range").items();
        let (lo, hi) = (r.first().map_or(0.0, number), r.get(1).map_or(0.0, number));
        if let Some((i, v)) = f.values.iter().enumerate().find(|(_, v)| !(**v >= lo && **v <= hi)) {
            c.fail(format!("{what}[{i}] = {v:e} is outside [{lo}, {hi}]"));
        }
    }
    if x.has("rows_sum") {
        let want = number(x.get("rows_sum"));
        let rows = if f.shape.len() == 2 { f.shape[0].max(0) as usize } else { 1 };
        let cols = if rows > 0 && !f.values.is_empty() { f.values.len() / rows } else { 0 };
        for i in 0..rows {
            let sum: f64 = f.values[i * cols..(i + 1) * cols].iter().sum();
            if !((sum - want).abs() <= tol + rtol * want.abs()) {
                c.fail(format!("{what} row {i} sums to {sum:e}, expected {want} (tolerance {tol}, rtol {rtol})"));
            }
        }
    }
    if let Some(dir) = x.get("monotone").text() {
        let up = dir == "up";
        if let Some(i) = (1..f.values.len()).find(|&i| if up { f.values[i] < f.values[i - 1] } else { f.values[i] > f.values[i - 1] }) {
            c.fail(format!("{what} is not monotone {dir} at {i}"));
        }
    }
    if x.has("in_set") {
        let set: Vec<f64> = x.get("in_set").items().iter().map(number).collect();
        if let Some((i, v)) = f.values.iter().enumerate().find(|(_, v)| !set.iter().any(|w| close(**v, *w, tol, rtol, absolute))) {
            c.fail(format!("{what}[{i}] = {v:e} is in none of the expected values"));
        }
    }
}

// ---- the calls [mc_make, mc_method, mc_call] -------------------------------------------------------------------------

/// The construct values (the E records' form: case_value) as Params; None: one this runner cannot pass (recorded).
fn construct(c: &mut Case<'_>, list: &Node) -> Option<Params> {
    let mut p = Params::new();
    for k in list.items() {
        let kind = k.get("kind").str_or("");
        match case_value(kind, k.get("value"), k.get("cols").usize()) {
            Ok(CaseValue::Str(s)) => p.set(k.get("param").str_or(""), Value::Text(case_text(&s))),
            Ok(v) => p.set(k.get("param").str_or(""), value(&v)),
            Err(why) => {
                c.fail(format!("a construct value this runner cannot pass: {why}"));
                return None;
            }
        };
    }
    Some(p)
}

/// What one call did: Ok(slot) answered, Err(text) refused; None: the runner could not make it (recorded, or a SKIP
/// reason in `skip`).
fn do_call(c: &mut Case<'_>, call: &Node, op: &str, name: &str, on: &str, skip: &mut Option<String>) -> Option<Result<Slot, String>> {
    fn refused<T>(e: Error) -> Result<T, String> {
        Err(e.text().to_owned())
    }
    let mut s =Slot { value: f64::NAN, ..Slot::default() };
    let result: Result<(), String> = match op {
        "method" => {
            let mut values = Vec::new();
            for v in call.get("values").items() {
                values.push((v.get("key").str_or("").to_owned(), call_value(c, v)?));
            }
            let mut inputs = Vec::new();
            for a in call.get("arrays").items() {
                match input(c, a)? {
                    Ok(i) => inputs.push(i),
                    Err(why) => {
                        *skip = Some(why);
                        return None;
                    }
                }
            }
            let mut x = None;
            let mut y: Option<Target<'_>> = None;
            let mut options = Options::new();
            for (k, v) in values {
                options = options.keyword(&k, v);
            }
            for i in &inputs {
                let as_view = || view_of(i);
                match i.to.as_str() {
                    "x" | "y" | "weights" => match as_view() {
                        Ok(v) if i.to == "x" => x = Some(v),
                        Ok(v) if i.to == "y" => y = Some(Target::from(v)),
                        Ok(v) => options = options.sample_weight(v),
                        Err(_) if i.to == "y" && matches!(i.owned, Owned::Text(_)) => {
                            if let Owned::Text(p) = &i.owned {
                                y = Some(Target::from(p));
                            }
                        }
                        Err(why) => {
                            *skip = Some(why);
                            return None;
                        }
                    },
                    _ => match block_ref(i) {
                        Ok(r) => options = options.array(&i.key, r),
                        Err(e) => {
                            c.fail(format!("array {}: {}", i.key, e.text()));
                            return None;
                        }
                    },
                }
            }
            let Some(model) = c.slot_mut(on).and_then(|s| s.model.as_mut()) else { return None };
            let answer = model.call_member(name, x, y, &options);
            drop(options);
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
        "attribute" => {
            let model = c.slot(on)?.model.as_ref()?;
            match model.attribute_stored(name) {
                Ok(o) => {
                    let mut f = match &o {
                        Some(out) => output_field(out),
                        None => Field { dtype: -1, ..Field::default() },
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
        "digest" => match c.slot(on)?.model.as_ref()?.digest() {
            Ok(d) => {
                s.fields.push(("digest".to_owned(), text_field(&d)));
                Ok(())
            }
            Err(e) => refused(e),
        },
        "save" => match c.slot(on)?.model.as_ref()?.save().and_then(|b| Estimator::model_format(&b).map(|f| (b, f))) {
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
            let p = construct(c, call.get("construct"))?;
            match Estimator::new(name, &p) {
                Ok(m) => {
                    s.model = Some(m);
                    Ok(())
                }
                Err(e) => refused(e),
            }
        }
        "clone" => match c.slot(on)?.model.as_ref()?.clone_unfitted() {
            Ok(m) => {
                s.model = Some(m);
                Ok(())
            }
            Err(e) => refused(e),
        },
        "set_params" => {
            let mut p = Params::new();
            for v in call.get("values").items() {
                let val = call_value(c, v)?;
                p.set(v.get("key").str_or(""), val);
            }
            match c.slot_mut(on)?.model.as_mut()?.set_params(&p) {
                Ok(()) => Ok(()),
                Err(e) => refused(e),
            }
        }
        other => {
            c.fail(format!("an op {other} this runner does not know"));
            return None;
        }
    };
    Some(result.map(|()| s))
}

fn run_call(c: &mut Case<'_>, call: &Node) -> Result<(), String> {
    let (op, name) = (call.get("op").str_or(""), call.get("name").str_or(""));
    let (on, as_) = (call.get("on").str_or(""), call.get("as").str_or(""));
    op.clone_into(&mut c.op);
    if op != "make" && op != "load" && c.slot(on).and_then(|s| s.model.as_ref()).is_none() {
        c.fail(format!("on {on}: no such state (refused, or never made)"));
        return Ok(());
    }
    let mut skip = None;
    let Some(answer) = do_call(c, call, op, name, on, &mut skip) else {
        return skip.map_or(Ok(()), Err);
    };
    if let Some(r) = refusal_here(c, call.get("refusal")) {
        check_refusal(c, answer.err(), r);
        return Ok(());
    }
    match answer {
        Err(got) => c.fail(format!("{} refused: {got}", if name.is_empty() { op } else { name })),
        Ok(slot) => {
            if !as_.is_empty() {
                c.slots.push((as_.to_owned(), slot));
            } else {
                c.slots.push((String::new(), slot)); // (unnamed: read by its expectations below, freed at the end)
            }
            let sname = c.slots.last().map(|(k, _)| k.clone()).unwrap_or_default();
            for x in call.get("expect").items() {
                expect(c, &sname, x);
            }
        }
    }
    Ok(())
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
    };
    let skipped = |c: &Case<'_>, why: String| Err(format!("SKIPPED member case {}.{}: {why}", c.lane, c.name));
    let outcome = (|| {
        match column_matches(r.get("column").str_or(""), col) {
            None => {
                c.fail(format!("a column word {} this runner does not know", r.get("column").str_or("")));
                return Ok(());
            }
            Some(false) => return Ok(()),
            Some(true) => {}
        }
        for call in r.get("calls").items() {
            if let Some(k) = call.get("classes").int().filter(|&k| k != 0 && k != -1) {
                return skipped(&c, format!("its fit states the classes word {k}; the crate's fit passes the core's label encoding only"));
            }
        }
        for f in r.get("files").items() {
            let path = format!("{}/{}", case_dir(), f.get("name").str_or(""));
            if let Err(e) = std::fs::write(&path, f.get("text").str_or("")) {
                c.fail(format!("the case's file {path} could not be written: {e}"));
                return Ok(());
            }
        }
        if let Some(est) = r.get("estimator").text() {
            let Some(p) = construct(&mut c, r.get("construct")) else { return Ok(()) };
            let made = Estimator::new(est, &p);
            if let Some(refusal) = refusal_here(&c, r.get("refusal")) {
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
            if let Err(why) = run_call(&mut c, call) {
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
    let failures = each(&cases().member_cases, |r, out| {
        if let Err(why) = run_case(r, &col, out) {
            skips.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(why);
        }
    });
    for why in skips.into_inner().unwrap_or_default() {
        println!("{why}");
    }
    report(failures);
}
