// SPDX-License-Identifier: Apache-2.0
//! Replays the language-neutral conformance cases from THE ONE SHARED CASE FILE, src/capi/tests/conformance.cases
//! (tools/ops/conformance_cases.py writes it; $MOJOLEARN_CASES names another copy, the sabotage arm's; lane thin2-g1,
//! adapters-dedup-PLAN.md Layer 3), through the crate's by-name API, as the R package's tests/testthat/test-conformance.R
//! replays them: every served estimator constructs with its defaults, one invalid value per estimator is refused with
//! the core's exact text at the stage Python refuses it, an unknown fit keyword is refused in Python's words, numeric
//! labels round-trip through the core, a target axis gives one output column per target, the column cases (digest,
//! device, numeric mode) hold on the linked library, every function's inline cases replay, and a list-form method cuts
//! a fit of several outputs. What the file does not hold and only the generated types know (the types with a fit, the
//! list-form calls) is `mojolearn::estimators::registry` (generated, hidden); what the
//! core answers (a fit's inputs, has_method / has_attribute, a function's arrays) is read from the core.
//! (Deleted: tests/generated/conformance_cases.rs, the cases as Rust data.)
//!
//! The file is read ONCE per test binary (a `OnceLock`); each test collects every failing case and reports them
//! together (one failure does not hide the next).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use mojolearn::estimators::registry;
use mojolearn::{
    call_function, column, ArrayData, ArrayRef, Attribute, Bf16, DateTimes, Device, Error, Estimator, F16, FunctionOutput, Labels, MatrixView,
    Mode, Options, Output, Outputs, PackedText, Params, SavedState, Target, Value,
};

// ---- the case file -----------------------------------------------------------------------------------------------

/// One JSON value of a record (the file's format: one record per line, its kind, then the value as pre-order
/// TAB-separated tokens: n, t, f, i<int>, d<float> ("nan", "inf", "-inf"), s<text>, a<n>, o<n> with k<key> before each
/// entry's value; texts escape \\ \t \n \r \xNN).
#[derive(Clone, Debug)]
enum Node {
    Null,
    Bool(bool),
    Int(i64),
    /// An int beyond i64 (the format's ints have any size: Python's int, tools/ops/conformance_cases.py read_cases):
    /// its digits, whole, and its nearest f64 (Python's float(int)), which `number` reads; `int` gives None.
    Wide(String, f64),
    Float(f64),
    Str(String),
    Array(Vec<Node>),
    Object(Vec<(String, Node)>),
}

static NULL: Node = Node::Null;

impl Node {
    /// An object's entry by key, or null (Python's dict.get).
    fn get(&self, key: &str) -> &Node {
        match self {
            Node::Object(entries) => entries.iter().find(|(k, _)| k == key).map_or(&NULL, |(_, v)| v),
            _ => &NULL,
        }
    }

    fn has(&self, key: &str) -> bool {
        matches!(self, Node::Object(entries) if entries.iter().any(|(k, _)| k == key))
    }

    fn items(&self) -> &[Node] {
        match self {
            Node::Array(items) => items,
            _ => &[],
        }
    }

    fn entries(&self) -> &[(String, Node)] {
        match self {
            Node::Object(entries) => entries,
            _ => &[],
        }
    }

    fn text(&self) -> Option<&str> {
        match self {
            Node::Str(s) => Some(s),
            _ => None,
        }
    }

    fn str_or<'a>(&'a self, otherwise: &'a str) -> &'a str {
        self.text().unwrap_or(otherwise)
    }

    fn number(&self) -> Option<f64> {
        match self {
            Node::Int(i) => Some(*i as f64),
            Node::Wide(_, f) | Node::Float(f) => Some(*f),
            _ => None,
        }
    }

    /// The value as an i64. An int beyond i64 has no exact i64: it is refused in words (a panic, the runner's failure
    /// form), never None, which most readers turn into a default 0 / -1 (a count, index, seed or integer element).
    fn int(&self) -> Option<i64> {
        match self {
            Node::Int(i) => Some(*i),
            Node::Wide(digits, _) => panic!("the stated integer {digits} is beyond i64; this reader has no exact i64 form of it"),
            Node::Float(f) if f.is_finite() && f.fract() == 0.0 => Some(*f as i64),
            _ => None,
        }
    }

    fn usize(&self) -> usize {
        if let Node::Wide(digits, _) = self {
            // a row / column / output count beyond i64 has no exact form: refused in words, never 0
            panic!("the stated count {digits} is beyond i64; this reader has no exact form of it");
        }
        self.int().map_or(0, |i| usize::try_from(i).unwrap_or(0))
    }

    /// Python's truth of the value.
    fn truthy(&self) -> bool {
        match self {
            Node::Null => false,
            Node::Bool(b) => *b,
            Node::Int(i) => *i != 0,
            Node::Wide(..) => true,
            Node::Float(f) => *f != 0.0,
            Node::Str(s) => !s.is_empty(),
            Node::Array(v) => !v.is_empty(),
            Node::Object(e) => !e.is_empty(),
        }
    }
}

fn unescape(s: &str) -> String {
    if !s.contains('\\') {
        return s.to_owned();
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c != b'\\' || i + 1 >= bytes.len() {
            out.push(c);
            i += 1;
            continue;
        }
        i += 1;
        match bytes[i] {
            b't' => out.push(b'\t'),
            b'n' => out.push(b'\n'),
            b'r' => out.push(b'\r'),
            b'x' if i + 2 < bytes.len() => {
                match std::str::from_utf8(&bytes[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok()) {
                    Some(v) => {
                        out.push(v);
                        i += 2;
                    }
                    None => out.push(b'x'),
                }
            }
            other => out.push(other),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse(toks: &[&str], at: &mut usize) -> Result<Node, String> {
    let tok = *toks.get(*at).ok_or("the record ends inside a value")?;
    *at += 1;
    let (head, rest) = tok.split_at(tok.char_indices().nth(1).map_or(tok.len(), |(k, _)| k));
    Ok(match head {
        "n" => Node::Null,
        "t" => Node::Bool(true),
        "f" => Node::Bool(false),
        "i" => match rest.parse::<i64>() {
            Ok(i) => Node::Int(i),
            // an int beyond i64 (a scale of 2^121): held whole, never a parse stop
            Err(e) if matches!(e.kind(), std::num::IntErrorKind::PosOverflow | std::num::IntErrorKind::NegOverflow) => {
                Node::Wide(rest.to_owned(), rest.parse().map_err(|_| format!("an int token {tok:?}"))?)
            }
            Err(_) => return Err(format!("an int token {tok:?}")),
        },
        "d" => Node::Float(match rest {
            "nan" => f64::NAN,
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            _ => rest.parse().map_err(|_| format!("a float token {tok:?}"))?,
        }),
        "s" => Node::Str(unescape(rest)),
        "a" | "o" => {
            let count: usize = rest.parse().map_err(|_| format!("a count token {tok:?}"))?;
            // (a count past the record's tokens fails below, "the record ends inside a value"; the reservation is
            // bounded by the tokens left, so a malformed count never asks for more memory than the line holds)
            let count_cap = count.min(toks.len().saturating_sub(*at));
            if head == "a" {
                let mut items = Vec::with_capacity(count_cap);
                for _ in 0..count {
                    items.push(parse(toks, at)?);
                }
                Node::Array(items)
            } else {
                let mut entries = Vec::with_capacity(count_cap);
                for _ in 0..count {
                    let key = toks.get(*at).and_then(|k| k.strip_prefix('k')).ok_or("an object entry without its k<key> token")?;
                    *at += 1;
                    let key = unescape(key);
                    entries.push((key, parse(toks, at)?));
                }
                Node::Object(entries)
            }
        }
        _ => return Err(format!("a token {tok:?} of no kind")),
    })
}

/// A construct or refusal value of a case, as the file states it read AS ITS KIND (plan.stated_value).
#[derive(Clone, Debug)]
enum CaseValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    None,
    Numbers(Vec<f64>),
    Array { data: Vec<f64>, cols: usize },
    Texts(Vec<String>),
    Integers(Vec<i64>),
}

/// A number, or the words inf / -inf / nan (the function cases' spelling).
fn stated_float(v: &Node) -> Option<f64> {
    match v {
        Node::Str(s) => match s.trim().to_ascii_lowercase().as_str() {
            "inf" | "+inf" => Some(f64::INFINITY),
            "-inf" => Some(f64::NEG_INFINITY),
            "nan" => Some(f64::NAN),
            w => w.parse().ok(),
        },
        other => other.number(),
    }
}

fn stated_int(v: &Node) -> Option<i64> {
    match v {
        Node::Str(s) => s.trim().parse().ok(),
        Node::Wide(..) => None, // (beyond i64: the caller's "no Rust form" words, the case LEFT)
        other => other.int(),
    }
}

fn stated_bool(v: &Node) -> Option<bool> {
    match v {
        Node::Bool(b) => Some(*b),
        Node::Int(_) | Node::Float(_) => match v.number() {
            Some(x) if x == 0.0 || x == 1.0 => Some(x == 1.0),
            _ => None,
        },
        Node::Str(s) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" => Some(true),
            "false" | "0" | "no" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

fn numbers_of(v: &Node, words: bool) -> Option<Vec<f64>> {
    v.items().iter().map(|x| if words { stated_float(x) } else { x.number() }).collect()
}

/// A conformance value (kind, value, cols); Err: a value of no Rust form (the caller makes it a LEFT reason).
fn case_value(kind: &str, v: &Node, cols: usize) -> Result<CaseValue, String> {
    let no = || format!("the stated value {v:?} of kind {kind} has no Rust form");
    Ok(match kind {
        "None" | "none" => CaseValue::None,
        "int" => CaseValue::Int(stated_int(v).ok_or_else(no)?),
        "float" => CaseValue::Float(stated_float(v).ok_or_else(no)?),
        "bool" => CaseValue::Bool(stated_bool(v).ok_or_else(no)?),
        "str" => CaseValue::Str(v.text().ok_or_else(no)?.to_owned()),
        "numbers" => CaseValue::Numbers(numbers_of(v, false).ok_or_else(no)?),
        "array" => {
            let rows = v.items();
            if rows.iter().all(|r| matches!(r, Node::Array(_))) && !rows.is_empty() {
                let width = if cols > 0 { cols } else { rows[0].items().len() };
                let mut data = Vec::new();
                for row in rows {
                    if row.items().len() != width {
                        return Err(format!("an array value whose rows are not {width} numbers each"));
                    }
                    // (lane r8-cpp-rust: an element may be the format's number words inf / -inf / nan, as the C runner
                    // reads them)
                    data.extend(numbers_of(row, true).ok_or_else(no)?);
                }
                CaseValue::Array { data, cols: width }
            } else {
                // a flat value: its columns stated (row-major, an empty one 0 x cols), else a vector (lane r8-cpp-rust:
                // a flat value with cols was refused, as C++ did)
                let data = numbers_of(v, true).ok_or_else(no)?;
                if cols > 0 && data.len() % cols != 0 {
                    return Err(format!("a flat array value of {} numbers with {cols} columns stated", data.len()));
                }
                CaseValue::Array { data, cols }
            }
        }
        _ => return Err(format!("a conformance value of kind {kind:?} the Rust runner does not map")),
    })
}

/// The case file's words this runner knows (lane thin3-g1 audit). A word outside them means the file is newer than the
/// runner: the load fails, never a silent LEFT. (A known word the runner does not replay is LEFT with its reason.)
const KIND_WORDS: [&str; 14] = [
    "None", "none", "int", "float", "bool", "str", "numbers", "array", "bytes", "dict", "texts", "integers",
    "numeric_dict", "tree",
];
const FIT_FORM_WORDS: [&str; 6] = ["xy", "y_only", "label_counts", "y_column", "y_pairs", "epochs"];
const STAGE_WORDS: [&str; 5] = ["construct", "fit", "fit_data", "fit_xy", "call"];
const SKIP_WORDS: [&str; 5] = ["c_pending", "unrouted", "spec", "nested", "own_smoke"];

/// Err when an item of a {param, kind, value} list names a kind word outside KIND_WORDS.
fn kinds_known(list: &Node, what: &str) -> Result<(), String> {
    for item in list.items() {
        let kind = item.get("kind").str_or("");
        if !kind.is_empty() && !KIND_WORDS.contains(&kind) {
            return Err(format!("{what}: the unknown kind word {kind:?}"));
        }
    }
    Ok(())
}

/// Err when a refusal's kind or stage word is outside the runner's words.
fn refusal_known(r: &Node, what: &str) -> Result<(), String> {
    if matches!(r, Node::Null) || !r.truthy() {
        return Ok(());
    }
    let kind = r.get("kind").str_or("");
    let stage = r.get("stage").str_or("");
    if !kind.is_empty() && !KIND_WORDS.contains(&kind) {
        return Err(format!("{what}: its refusal has the unknown kind word {kind:?}"));
    }
    if !stage.is_empty() && !STAGE_WORDS.contains(&stage) {
        return Err(format!("{what}: its refusal has the unknown stage word {stage:?}"));
    }
    Ok(())
}

fn pairs_of(list: &Node) -> Result<Vec<(String, CaseValue)>, String> {
    list.items()
        .iter()
        .map(|item| {
            let param = item.get("param").str_or("").to_owned();
            case_value(item.get("kind").str_or(""), item.get("value"), item.get("cols").usize())
                .map(|v| (param.clone(), v))
                .map_err(|e| format!("{param}: {e}"))
        })
        .collect()
}

/// A fixture: X row-major, y, class codes and their count.
#[derive(Debug)]
struct Fixture {
    name: String,
    rows: usize,
    cols: usize,
    x: Vec<f64>,
    y: Vec<f64>,
    y_codes: Vec<i32>,
    classes: usize,
}

/// One value refused at a stage, with the core's exact text.
#[derive(Debug)]
struct Refusal {
    param: String,
    value: CaseValue,
    stage: String,
    text: String,
}

/// The device case: the other column's device is refused with this text, or SERVED where the case file says so
/// (`served`, dev-cpu, wave 6 decision 8: device='cpu' on a GPU library is forwarded to the CPU library beside it).
#[derive(Debug)]
struct DeviceCase {
    param: String,
    stage: String,
    on_cpu: String,
    on_gpu: String,
    cpu_served: bool,
    gpu_served: bool,
}

/// The mode case: a fast library refuses `identical` with this text.
#[derive(Debug)]
struct ModeCase {
    param: String,
    on_fast: String,
}

/// One estimator's cases.
#[derive(Debug)]
struct Case {
    estimator: String,
    fixture: String,
    construct: Vec<(String, CaseValue)>,
    refusal: Option<Refusal>,
    unknown_keyword: String,
    labels: bool,
    targets: i64,
    digest: bool,
    device: Option<DeviceCase>,
    mode: Option<ModeCase>,
    /// "xy", "y_only", "label_counts", "y_column" or "y_pairs".
    fit_form: String,
    gpu_only: bool,
    fit_keywords: Vec<(String, CaseValue)>,
    /// The X-less stage every fit of the case runs first, by name (the entry's before_fit_method).
    before_fit: Option<String>,
}

/// An array of a function case: its key, dtype word, rows, cols (0: a vector), elements (numbers; complex: 2 x count
/// (re, im) parts; TEXT: `texts`) and extents (empty: the rows x cols view).
#[derive(Debug)]
struct FnArray {
    key: String,
    dtype: String,
    rows: usize,
    cols: usize,
    data: Vec<f64>,
    texts: Vec<String>,
    /// The case's extents when it states a shape (`has_shape`; empty: a RANK-0 array, Python's float).
    shape: Vec<usize>,
    /// The case states a shape (its "shape" a list, [] included); else rows x cols. Was `!shape.is_empty()`, so a
    /// rank-0 array went as a (1,) vector: astro / mcrisk answered [1, n]-shaped outputs.
    has_shape: bool,
}

/// An expected output: its name, values and tolerance (0: the same bits); a TEXT field's exact first value; the
/// field's dtype word and extents where the case states them.
#[derive(Debug)]
struct FnExpect {
    name: String,
    values: Vec<f64>,
    tolerance: f64,
    text: Option<String>,
    dtype: Option<String>,
    shape: Option<Vec<usize>>,
    /// lane mrun2-g1 (cases2: function_smoke.c's econtains): a substring the TEXT field must hold (its values' NULs
    /// read as newlines); the expectation is then that alone
    contains: Option<String>,
}

/// One inline case of a function: its values and arrays, then its expectations or its exact refusal text.
#[derive(Debug)]
struct FnCase {
    source: String,
    values: Vec<(String, CaseValue)>,
    arrays: Vec<FnArray>,
    expect: Vec<FnExpect>,
    refusal: Option<String>,
    /// lane r8-cpp-rust: the column the case is for ("" / "any": every column), as the C runner's case_skip reads it
    column: String,
}

/// One function's generic case.
#[derive(Debug)]
struct FunctionCase {
    path: String,
    skip: Option<String>,
    unknown_keyword: String,
    refusal: Option<Refusal>,
    twice: bool,
    cases: Vec<FnCase>,
    /// audit r8-cpp-rust: the record's "verify" values (the core verify lane's succeeding call) when they need no made
    /// state and no array: the other values the stated refusal is given beside its param when no inline case succeeds
    verify_base: Option<FnCase>,
}

/// audit r8-cpp-rust: the stated refusals no replay could reach (no succeeding case, no verify values, no refused case
/// of the same words; or a function this column does not run), counted and printed. Round 8's C++ log had 17; the
/// verify values and same-words refused cases reach 8 of them. A function this column does not run is LEFT by its
/// column refusal (parallel_classical's 3 on a CPU library); any other LEFT one must be of this list, else the run
/// fails: tokenizer_for and diffusion_pseudotime (their verify values make an estimator state), read_pairs,
/// verify_compare and verify_challenge (they read files), exporters.onnx.write (it writes a file; the record has no
/// case and verify_none), single_cell_plan (no case). As the C++ runner's list.
const SCHEMA_REFUSALS_LEFT_OK: [&str; 7] = [
    "lm_corpus.tokenizer_for",
    "manifold.diffusion_pseudotime",
    "adapters.medimage.read_pairs",
    "verify_compare",
    "verify_challenge",
    "exporters.onnx.write",
    "adapters.single_cell.single_cell_plan",
];
static SCHEMA_REFUSALS_LEFT: AtomicUsize = AtomicUsize::new(0);
/// audit r8-cpp-rust: function cases of another column (the C runner's case_skip), not replayed: counted and printed.
static FUNCTION_CASES_OTHER_COLUMN: AtomicUsize = AtomicUsize::new(0);

/// The case file as the tests replay it.
#[derive(Debug, Default)]
struct Cases {
    schema_hash: i64,
    fixtures: Vec<Fixture>,
    cases: Vec<Case>,
    /// (estimator, why) of every E record with no case here (never silent).
    skipped: Vec<(String, String)>,
    refused_by_name: Vec<String>,
    /// The specifications (skip "spec": no fit), each with its record's construct values (LeavePOut's p,
    /// PredefinedSplit's test_fold): each constructs from them.
    construct_only: Vec<(String, Vec<(String, CaseValue)>)>,
    functions: Vec<FunctionCase>,
    /// (function, why) of every function case or stated refusal the runner cannot carry.
    function_left: Vec<(String, String)>,
    splits: Vec<Node>,
    /// The member cases (M records), replayed by the member_cases module.
    member_cases: Vec<Node>,
    /// The file's records by kind, and the header's counts.
    records: Vec<(char, usize, usize)>,
}

/// The case format's dtype words, every one (tools/ops/conformance_cases.py DTYPES, THE ONE dtype table): the crate
/// hands each as given (BF16 as [`Bf16`] raw bits, BOOL as `bool` bytes described at the call, DATETIME_NS as
/// [`DateTimes`]). (lane r8-cpp-rust: BF16 and BOOL were missing, so every conformance test panicked reading the file
/// at tanimoto_similarity's BOOL array.) (lane w10-glcm: F16, the case's float values encoded once to their IEEE half
/// bits and passed as [`F16`]; the verify lane's call of models.safetensors.widen_f16 became a case, and the word
/// missing here failed the load of every conformance test.)
const ARRAY_DTYPES: [&str; 14] =
    ["F32", "F64", "I32", "I64", "U8", "BF16", "U32", "I8", "C64", "C128", "TEXT", "BOOL", "DATETIME_NS", "F16"];

/// The IEEE binary16 bits of `v`, rounded to nearest even from the f64 itself (no f32 step, so no double rounding);
/// inf / nan / overflow and subnormals as IEEE says. Test data only: the crate never converts.
fn f16_bits(v: f64) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 48) & 0x8000) as u16;
    let exp = ((b >> 52) & 0x7ff) as i32;
    let man = b & 0x000f_ffff_ffff_ffff;
    if exp == 0x7ff {
        return sign | if man != 0 { 0x7e00 } else { 0x7c00 };
    }
    let e = exp - 1023 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    let round = |m: u64, shift: u32| -> u16 {
        let q = m >> shift;
        let rem = m & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        (if rem > half || (rem == half && q & 1 == 1) { q + 1 } else { q }) as u16
    };
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        // a subnormal half: the 53-bit significand in units of 2^-24 (a carry to 0x400 is the smallest normal)
        return sign | round(man | (1u64 << 52), (43 - e) as u32);
    }
    // a normal half: exponent and the top 10 fraction bits (a carry into the exponent is right, up to inf)
    sign | round(((e as u64) << 52) | man, 42)
}

fn case_path() -> String {
    std::env::var("MOJOLEARN_CASES")
        .ok()
        .filter(|p| !p.is_empty())
        .unwrap_or_else(|| format!("{}/../../src/capi/tests/conformance.cases", env!("CARGO_MANIFEST_DIR")))
}

fn cases() -> &'static Cases {
    static CASES: OnceLock<Cases> = OnceLock::new();
    CASES.get_or_init(|| match load() {
        Ok(c) => c,
        Err(e) => panic!("the case file {}: {e}", case_path()),
    })
}

fn load() -> Result<Cases, String> {
    let path = case_path();
    let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
    let mut out = Cases::default();
    let mut header = std::collections::HashMap::new();
    let mut by_kind: std::collections::HashMap<char, Vec<Node>> = std::collections::HashMap::new();
    for (n, line) in text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('#') {
            let words: Vec<&str> = rest.split_whitespace().collect();
            if words.len() == 3 && words[0] == "count" && words[1].len() == 1 {
                header.insert(words[1].chars().next().unwrap_or(' '), words[2].parse::<usize>().map_err(|e| e.to_string())?);
            }
            if words.len() >= 2 && words[0] == "schema_hash" {
                out.schema_hash = words[1].parse().map_err(|_| format!("line {}: a schema_hash line", n + 1))?;
            }
            continue;
        }
        let toks: Vec<&str> = line.split('\t').collect();
        let kind = toks[0].chars().next().unwrap_or(' ');
        // (lane mrun-g1: a record of a kind outside the file's six is a malformed file, never kept unread)
        if toks[0].len() != 1 || !"FESVXM".contains(kind) {
            return Err(format!("line {}: a record of kind {:?}", n + 1, toks[0]));
        }
        let mut at = 1;
        let v = parse(&toks, &mut at).map_err(|e| format!("line {}: {e}", n + 1))?;
        if at != toks.len() {
            return Err(format!("line {}: {} tokens after the value", n + 1, toks.len() - at));
        }
        by_kind.entry(kind).or_default().push(v);
    }
    for kind in ['F', 'E', 'S', 'V', 'X', 'M'] {
        let got = by_kind.get(&kind).map_or(0, Vec::len);
        let want = header.get(&kind).copied().unwrap_or(0);
        out.records.push((kind, got, want));
        if got != want {
            return Err(format!("{got} {kind} records, the header counts {want}"));
        }
    }
    let fixtures = by_kind.remove(&'F').unwrap_or_default();
    let [fixtures] = <[Node; 1]>::try_from(fixtures).map_err(|_| "the file holds no single fixture record".to_owned())?;
    let mut fixtures_left = std::collections::HashMap::new();
    for (name, fx) in fixtures.entries() {
        // a fixture the Rust Fixture cannot hold (no rows / cols, a non-numeric x) is LEFT with its reason, and the
        // cases naming it are skipped
        let x = numbers_of(fx.get("x"), false);
        let y = numbers_of(fx.get("y"), false);
        let codes: Option<Vec<i32>> = fx.get("y_codes").items().iter().map(|c| c.int().and_then(|c| i32::try_from(c).ok())).collect();
        if let Node::Wide(digits, _) = fx.get("classes") {
            // (a class count beyond i64 has no exact form: LEFT in words, never the count of y_codes in its place)
            fixtures_left.insert(name.clone(), format!("its classes {digits} is beyond i64"));
            continue;
        }
        match (fx.get("rows").int(), fx.get("cols").int(), x, y, codes) {
            (Some(rows), Some(cols), Some(x), Some(y), Some(y_codes)) => {
                let classes = fx.get("classes").int().map_or_else(
                    || y_codes.iter().collect::<std::collections::BTreeSet<_>>().len(),
                    |c| usize::try_from(c).unwrap_or(0),
                );
                out.fixtures.push(Fixture {
                    name: name.clone(),
                    rows: usize::try_from(rows).unwrap_or(0),
                    cols: usize::try_from(cols).unwrap_or(0),
                    x,
                    y,
                    y_codes,
                    classes,
                });
            }
            _ => {
                fixtures_left.insert(name.clone(), "no rows / cols, or values that are no numbers".to_owned());
            }
        }
    }
    for e in by_kind.remove(&'E').unwrap_or_default() {
        member_record(&e, &fixtures_left, &mut out)?;
    }
    for f in by_kind.remove(&'X').unwrap_or_default() {
        function_record(&f, &mut out)?;
    }
    out.splits = by_kind.remove(&'S').unwrap_or_default();
    out.member_cases = by_kind.remove(&'M').unwrap_or_default();
    Ok(out)
}

// the member cases (M records): the interpreter of src/capi/tests/member_cases_run.h through the public API
#[path = "conformance/member_cases.rs"]
mod member_cases;

/// E record `e`: a whole skip (spec: construct only; c_pending, unrouted: refused by name; nested, own_smoke), a case
/// the Rust replay leaves (with its reason), or the case. Err: a word outside the runner's words (the load fails).
fn member_record(e: &Node, fixtures_left: &std::collections::HashMap<String, String>, out: &mut Cases) -> Result<(), String> {
    let name = e.get("name").str_or("").to_owned();
    let skip = match e.get("skip") {
        Node::Int(0) => String::new(),
        Node::Int(5) => "nested".to_owned(),
        Node::Int(6) => "own_smoke".to_owned(),
        Node::Int(k) => k.to_string(),
        Node::Wide(digits, _) => digits.clone(), // (an int beyond i64: its digits, an unknown word, never "")
        other => other.str_or("").to_owned(),
    };
    if !skip.is_empty() && !SKIP_WORDS.contains(&skip.as_str()) {
        return Err(format!("{name}: the unknown skip word {skip:?}"));
    }
    kinds_known(e.get("construct"), &name)?;
    kinds_known(e.get("fit_keywords"), &name)?;
    refusal_known(e.get("refusal"), &name)?;
    let device_stage = e.get("device").get("stage").str_or("");
    if !device_stage.is_empty() && !STAGE_WORDS.contains(&device_stage) {
        return Err(format!("{name}: its device case has the unknown stage word {device_stage:?}"));
    }
    if SKIP_WORDS.contains(&skip.as_str()) {
        if skip == "c_pending" || skip == "unrouted" {
            out.refused_by_name.push(name.clone());
        }
        if skip == "spec" {
            // a specification (a GP kernel, a scorer, a splitter): no fit; what the runner can replay is its
            // construction, from the record's construct values (lane go-mixins: they were dropped, so LeavePOut,
            // PredefinedSplit, LeavePGroupsOut were made with no required parameter and refused)
            match pairs_of(e.get("construct")) {
                Ok(construct) => out.construct_only.push((name.clone(), construct)),
                Err(why) => {
                    out.skipped.push((name, format!("LEFT: the Rust case form: {why}")));
                    return Ok(());
                }
            }
        }
        out.skipped.push((name, skip));
        return Ok(());
    }
    let fixture = e.get("fixture").str_or("shared").to_owned();
    if let Some(why) = fixtures_left.get(&fixture) {
        out.skipped.push((name, format!("LEFT: its fixture {fixture}: {why}")));
        return Ok(());
    }
    let form = match e.get("fit_form") {
        Node::Int(k) => ["xy", "y_only", "label_counts", "y_column", "y_pairs"].get(usize::try_from(*k).unwrap_or(9)).map_or_else(|| k.to_string(), |s| (*s).to_owned()),
        Node::Wide(digits, _) => digits.clone(), // (an int beyond i64: its digits, an unknown word, never "xy")
        other => other.str_or("xy").to_owned(),
    };
    if !FIT_FORM_WORDS.contains(&form.as_str()) {
        return Err(format!("{name}: the unknown fit_form word {form:?}"));
    }
    if !registry::FITS.contains(&name.as_str()) {
        out.skipped.push((name, "its fit is not offered by the Rust adapter (estimators.rs lists why)".to_owned()));
        return Ok(());
    }
    let left = |why: String| (name.clone(), format!("LEFT: the Rust case form: {why}"));
    if form == "epochs" {
        out.skipped.push(left(format!("fit_form {form:?}, which tests/conformance.rs does not replay")));
        return Ok(());
    }
    // lane last-g1 (core11: the entry names the stage, "before_fit_method"): read from the case, by name (was the
    // generated registry's BEFORE_FIT, the template's guess of "the type's one X-less PARTIAL_FIT method": deleted)
    let before_fit = if e.get("before_fit").truthy() {
        match e.get("before_fit_method").str_or("") {
            "" => {
                out.skipped.push(left("its before_fit names no method (the case file predates before_fit_method)".to_owned()));
                return Ok(());
            }
            m => Some(m.to_owned()),
        }
    } else {
        None
    };
    let (construct, fit_keywords) = match (pairs_of(e.get("construct")), pairs_of(e.get("fit_keywords"))) {
        (Ok(c), Ok(k)) => (c, k),
        (Err(why), _) | (_, Err(why)) => {
            out.skipped.push(left(why));
            return Ok(());
        }
    };
    let r = e.get("refusal");
    let refusal = if matches!(r, Node::Null) {
        None
    } else {
        match case_value(r.get("kind").str_or(""), r.get("value"), 0) {
            Ok(value) => Some(Refusal {
                param: r.get("param").str_or("").to_owned(),
                value,
                stage: r.get("stage").str_or("").to_owned(),
                text: r.get("text").str_or("").to_owned(),
            }),
            Err(why) => {
                out.skipped.push(left(format!("its refusal: {why}")));
                return Ok(());
            }
        }
    };
    if let Node::Wide(digits, _) = e.get("targets") {
        // (a target count beyond i64 has no exact form: refused in words, never 0 targets)
        return Err(format!("{name}: its targets {digits} is beyond i64"));
    }
    let dev = e.get("device");
    let md = e.get("mode");
    out.cases.push(Case {
        estimator: name.clone(),
        fixture,
        construct,
        refusal,
        unknown_keyword: e.get("unknown_keyword").str_or("").to_owned(),
        labels: e.get("labels").truthy(),
        targets: e.get("targets").int().unwrap_or(0),
        digest: e.get("digest").truthy(),
        device: dev.truthy().then(|| DeviceCase {
            param: dev.get("param").str_or("").to_owned(),
            stage: dev.get("stage").str_or("").to_owned(),
            on_cpu: dev.get("on_cpu").get("text").str_or("").to_owned(),
            on_gpu: dev.get("on_gpu").get("text").str_or("").to_owned(),
            cpu_served: dev.get("on_cpu").get("served").truthy(),
            gpu_served: dev.get("on_gpu").get("served").truthy(),
        }),
        mode: md.truthy().then(|| ModeCase {
            param: md.get("param").str_or("").to_owned(),
            on_fast: md.get("on_fast").get("text").str_or("").to_owned(),
        }),
        fit_form: form,
        gpu_only: e.get("gpu_only").truthy(),
        fit_keywords,
        before_fit,
    });
    Ok(())
}

/// A function case's named value {key, kind, integer | number | text | tuple | texts | integers}.
fn fn_case_value(v: &Node) -> Result<CaseValue, String> {
    let kind = v.get("kind").str_or("");
    match kind {
        "texts" => v
            .get("texts")
            .items()
            .iter()
            .map(|s| s.text().map(str::to_owned).ok_or_else(|| "a texts value gives its texts".to_owned()))
            .collect::<Result<_, _>>()
            .map(CaseValue::Texts),
        "integers" => v
            .get("integers")
            .items()
            .iter()
            .map(|x| match x {
                Node::Int(i) => Ok(*i),
                _ => Err("an integers value gives its integers".to_owned()),
            })
            .collect::<Result<_, _>>()
            .map(CaseValue::Integers),
        "numbers" => numbers_of(v.get("tuple"), true).map(CaseValue::Numbers).ok_or_else(|| "a tuple that is no numbers".to_owned()),
        "None" => Ok(CaseValue::None),
        "int" | "bool" | "float" | "str" => {
            let field = match kind {
                "int" | "bool" => "integer",
                "float" => "number",
                _ => "text",
            };
            let mut raw = v.get(field);
            if matches!(raw, Node::Null) && kind == "bool" {
                raw = v.get("number");
            }
            if matches!(raw, Node::Null) {
                // absent: the kind's zero
                return Ok(match kind {
                    "int" => CaseValue::Int(0),
                    "bool" => CaseValue::Bool(false),
                    "float" => CaseValue::Float(0.0),
                    _ => CaseValue::Str(String::new()),
                });
            }
            case_value(kind, raw, 0).map_err(|why| format!("value {}: {why}", v.get("key").str_or("")))
        }
        _ => Err(format!("a function case value of kind {kind:?} the Rust runner does not map")),
    }
}

fn fn_case(c: &Node) -> Result<FnCase, String> {
    let values = c
        .get("values")
        .items()
        .iter()
        .map(|v| fn_case_value(v).map(|cv| (v.get("key").str_or("").to_owned(), cv)))
        .collect::<Result<Vec<_>, _>>()?;
    let mut arrays = Vec::new();
    for a in c.get("arrays").items() {
        let dtype = a.get("dtype").str_or("").to_owned();
        if !ARRAY_DTYPES.contains(&dtype.as_str()) {
            return Err(format!("array {} has dtype {dtype:?} (the Rust case form takes {})", a.get("key").str_or(""), ARRAY_DTYPES.join(" / ")));
        }
        let text = dtype == "TEXT";
        arrays.push(FnArray {
            key: a.get("key").str_or("").to_owned(),
            rows: a.get("rows").usize(),
            cols: a.get("cols").usize(),
            data: if text { Vec::new() } else { numbers_of(a.get("data"), true).ok_or("an array element that is no number")? },
            texts: if text { a.get("data").items().iter().map(|s| s.str_or("").to_owned()).collect() } else { Vec::new() },
            shape: a.get("shape").items().iter().map(Node::usize).collect(),
            has_shape: matches!(a.get("shape"), Node::Array(_)),
            dtype,
        });
    }
    let mut expect = Vec::new();
    for x in c.get("expect").items() {
        let dtype = x.get("dtype").text().map(str::to_owned);
        if let Some(d) = &dtype {
            if !ARRAY_DTYPES.contains(&d.as_str()) {
                return Err(format!("expects {} of dtype {d:?}, which the Rust case form does not name", x.get("name").str_or("")));
            }
        }
        let tolerance = match x.get("tolerance") {
            Node::Null => 0.0,
            t => stated_float(t).ok_or("a tolerance that is no number")?,
        };
        expect.push(FnExpect {
            name: x.get("name").str_or("").to_owned(),
            values: numbers_of(x.get("values"), true).ok_or("an expected value that is no number")?,
            tolerance,
            text: x.get("text").text().map(str::to_owned),
            dtype,
            shape: matches!(x.get("shape"), Node::Array(_)).then(|| x.get("shape").items().iter().map(Node::usize).collect()),
            contains: x.get("contains").text().map(str::to_owned),
        });
    }
    Ok(FnCase {
        source: c.get("source").str_or("").to_owned(),
        values,
        arrays,
        expect,
        refusal: c.get("refusal").text().filter(|t| !t.is_empty()).map(str::to_owned),
        column: c.get("column").str_or("").to_owned(),
    })
}

fn function_record(f: &Node, out: &mut Cases) -> Result<(), String> {
    let path = f.get("function").str_or("").to_owned();
    // (lane thin3-g1 audit) every word known before any case is read: a newer file than the runner fails the load
    refusal_known(f.get("refusal"), &path)?;
    for k in f.get("cases").items() {
        kinds_known(k.get("values"), &path)?;
        for a in k.get("arrays").items().iter().chain(k.get("expect").items()) {
            if let Some(d) = a.get("dtype").text() {
                if !ARRAY_DTYPES.contains(&d) {
                    return Err(format!("{path}: the unknown dtype word {d:?}"));
                }
            }
        }
    }
    let r = f.get("refusal");
    let refusal = if r.truthy() {
        match case_value(r.get("kind").str_or(""), r.get("value"), 0) {
            Ok(value) => Some(Refusal {
                param: r.get("param").str_or("").to_owned(),
                value,
                stage: r.get("stage").str_or("").to_owned(),
                text: r.get("text").str_or("").to_owned(),
            }),
            Err(why) => {
                out.function_left.push((path.clone(), format!("its stated refusal: {why}")));
                None
            }
        }
    } else {
        None
    };
    let mut cases = Vec::new();
    for (n, k) in f.get("cases").items().iter().enumerate() {
        match fn_case(k) {
            Ok(c) => cases.push(c),
            Err(why) => out.function_left.push((path.clone(), format!("case {n} ({}): {why}", k.get("source").str_or("")))),
        }
    }
    let skip = f.get("skip");
    // audit r8-cpp-rust: the verify lane's values, read as a case (values only: one that makes a state or takes arrays
    // is not a stand-in here)
    let v = f.get("verify");
    let verify_base = if v.truthy() && !v.get("makes").truthy() && v.get("arrays").items().is_empty()
        && !v.get("values").items().is_empty()
    {
        fn_case(v).ok()
    } else {
        None
    };
    out.functions.push(FunctionCase {
        skip: skip.truthy().then(|| skip.text().map_or_else(|| format!("{skip:?}"), str::to_owned)),
        unknown_keyword: f.get("unknown_keyword").str_or("").to_owned(),
        refusal,
        twice: f.get("twice").truthy(),
        cases,
        verify_base,
        path,
    });
    Ok(())
}

// ---- the replay ----------------------------------------------------------------------------------------------------

/// True when the case's fit needs a GPU kernel and the linked library is a CPU column: its fit is refused in words
/// (the record's "gpu_only": IVFIndex), so the fit-based checks give way to that one refusal.
fn gpu_only_here(case: &Case) -> bool {
    case.gpu_only && column().map_or(true, |c| c.device == Device::Cpu)
}

fn fixture(case: &Case) -> &'static Fixture {
    match cases().fixtures.iter().find(|f| f.name == case.fixture) {
        Some(f) => f,
        None => panic!("{}: no fixture {}", case.estimator, case.fixture),
    }
}

fn x_of(fx: &'static Fixture) -> MatrixView<'static, f64> {
    match MatrixView::new(&fx.x, fx.rows, fx.cols) {
        Ok(x) => x,
        Err(e) => panic!("fixture {}: {e}", fx.name),
    }
}

fn value(v: &CaseValue) -> Value {
    match v {
        CaseValue::Int(i) => Value::Int(*i),
        CaseValue::Float(f) => Value::Float(*f),
        CaseValue::Bool(b) => Value::Bool(*b),
        CaseValue::Str(s) => Value::Text(repository_text(s)),
        CaseValue::None => Value::None,
        CaseValue::Numbers(n) => Value::Numbers(n.clone()),
        CaseValue::Array { data, cols } => Value::Array { data: data.clone(), cols: *cols },
        CaseValue::Texts(t) => Value::texts(t),
        CaseValue::Integers(i) => Value::integers(i),
    }
}

/// A case text naming a repository file or output directory ("src/..." or "build/...": lm_corpus.prepare's corpus,
/// rank file and cache) is relative to the repository root, and `cargo test` runs in this crate's directory
/// (rust/mojolearn, two levels below the root): it is resolved against the root.
fn repository_text(s: &str) -> String {
    if s.starts_with("src/") || s.starts_with("build/") {
        format!("{}/../../{s}", env!("CARGO_MANIFEST_DIR"))
    } else {
        s.to_owned()
    }
}

/// The case's construct values with `extra` added (`extra` wins), as test-conformance.R `case_params`.
fn params(case: &Case, extra: Option<(&str, Value)>) -> Params {
    let mut p = construct_params(&case.construct);
    if let Some((k, v)) = extra {
        p.set(k, v);
    }
    p
}

/// A record's construct values as the construction's parameters.
fn construct_params(construct: &[(String, CaseValue)]) -> Params {
    let mut p = Params::new();
    for (k, v) in construct {
        p.set(k, value(v));
    }
    p
}

/// y of the case's fit: class codes where fit takes them, the fixture's y where it takes y, else none
/// (test-conformance.R:36-42).
fn y_of(est: &Estimator, fx: &'static Fixture) -> Result<Option<Target<'static>>, Error> {
    let fit = est.method_info("fit")?;
    Ok(if fit.takes_class_codes() {
        Some(Target::codes(&fx.y_codes, fx.classes))
    } else if fit.takes_y() {
        Some(Target::from(&fx.y[..]))
    } else {
        None
    })
}

fn fit_case(case: &Case, p: &Params) -> Result<Estimator, Error> {
    let mut est = Estimator::new(&case.estimator, p)?;
    fit_by_form(case, &mut est, &Options::new())?;
    Ok(est)
}

/// The case's fit in its fit form: X and y; y alone (fit without X); X a column of ones beside y (a label-count fit);
/// y_column (no X, the fixture's y as rows x 1); y_pairs (X, and y rows x 2 float32: the fixture's code, its y). Its
/// fit keywords join `options`; its before_fit method (the entry's X-less stage, by name) runs first.
fn fit_by_form(case: &Case, est: &mut Estimator, options: &Options<'_>) -> Result<(), Error> {
    let fx = fixture(case);
    if let Some(method) = case.before_fit.as_deref() {
        est.fit_method(method, None, None, &Options::new())?;
    }
    let options = case.fit_keywords.iter().fold(options.clone(), |o, (k, v)| o.keyword(k, value(v)));
    let options = &options;
    // the fit's inputs as the core describes them (cpp/tests/conformance.cpp `fit_case`, capi_smoke.c): a fit taking
    // no X is y only whatever the record's form (a forecaster's series, a model whose arrays are its constructor's:
    // was given X, "exogenous regressors are not implemented", "fit() takes no data"), and an X of rank 3 is the
    // fixture's rows x cols as n x cols x 1 (was the matrix: "X must be 3-D", "X must have at least 3 dimensions")
    let inputs = est.method_info("fit")?.inputs();
    let form = match case.fit_form.as_str() {
        f if inputs & mojolearn_sys::MOJOLEARN_INPUT_X == 0 && f != "y_column" && f != "y_pairs" => "y_only",
        f => f,
    };
    match form {
        "y_only" => {
            // targets of a y-only fit are one row of the fixture's targets (capi_smoke.c's form: a series of n
            // observations; was a vector, n observations of one row read as "n_obs=1")
            let y = match y_of(est, fx)? {
                Some(Target::Numeric(_)) => Some(Target::from(MatrixView::new(&fx.y, 1, fx.rows)?)),
                other => other,
            };
            est.fit_without_x(y, options)
        }
        "label_counts" => {
            let y = y_of(est, fx)?;
            let ones = vec![1.0f64; fx.rows];
            est.fit(MatrixView::new(&ones, fx.rows, 1)?, y, options)
        }
        "y_column" => est.fit_without_x(Some(Target::from(MatrixView::new(&fx.y, fx.rows, 1)?)), options),
        "y_pairs" => {
            let pairs: Vec<f32> =
                fx.y_codes.iter().zip(&fx.y).flat_map(|(&code, &y)| [code as f32, y as f32]).collect();
            est.fit(x_of(fx), Some(Target::from(MatrixView::new(&pairs, fx.rows, 2)?)), options)
        }
        _ => {
            let y = match y_of(est, fx)? {
                // a forecaster taking its times beside the series (ProphetForecaster "X:given[o]", "y:F32[s,o]";
                // fixture series_times) reads y SERIES-MAJOR, one series of `rows` observations (1 x rows), X the
                // rows' times, as capi_smoke.c case_fit_of (lane SFIX-TS) and Go's caseXY (was rows x 1: "y and t
                // lengths differ, or fewer than 2 points")
                Some(Target::Numeric(_)) if fx.name == "series_times" => Some(Target::from(MatrixView::new(&fx.y, 1, fx.rows)?)),
                other => other,
            };
            if inputs & mojolearn_sys::MOJOLEARN_INPUT_X3 != 0 {
                est.fit(mojolearn::View::sequences(&fx.x, fx.rows, fx.cols, 1)?, y, options)
            } else {
                est.fit(x_of(fx), y, options)
            }
        }
    }
}

/// Whether the case's fit takes a matrix X (its form xy and its X of rank 2): the numeric and text labels and the
/// target axis are replayed only then (they fit and predict a matrix X), as cpp/tests/conformance.cpp's `xy`.
fn fits_matrix_x(case: &Case) -> bool {
    let inputs = match Estimator::new(&case.estimator, &params(case, None)).and_then(|m| m.method_info("fit")) {
        Ok(fit) => fit.inputs(),
        Err(_) => return true, // (the labels case reports the construction's refusal itself)
    };
    !matches!(case.fit_form.as_str(), "y_only" | "label_counts" | "y_column" | "y_pairs")
        && inputs & mojolearn_sys::MOJOLEARN_INPUT_X != 0
        && inputs & mojolearn_sys::MOJOLEARN_INPUT_X3 == 0
}

/// The refusal's text must be the case's text EXACTLY: the adapter passes the core's whole text through, so any
/// difference (a word, a prefix, a suffix) is a failure, never matched loosely.
fn expect_refused(failures: &mut Vec<String>, what: &str, got: Result<(), Error>, text: &str) {
    match got {
        Ok(()) => failures.push(format!("{what}: not refused (expected {text:?})")),
        Err(e) if e.text() == text => {}
        Err(e) => failures.push(format!("{what}: refused with {:?}, expected {text:?}", e.text())),
    }
}

fn report(mut failures: Vec<String>) {
    failures.sort();
    assert!(failures.is_empty(), "{} failing case(s):\n{}", failures.len(), failures.join("\n"));
}

/// The cases are independent: they run over every core of the machine (MOJOLEARN_TEST_WORKERS caps the workers,
/// e.g. 4 on a laptop), each worker taking the next case; the core's process lock serializes the calls of every kind
/// that is not free-threaded (header "THREADS"; construction and the schema reads take none). Returns every failure.
fn each_case(check: impl Fn(&'static Case, &mut Vec<String>) + Sync) -> Vec<String> {
    each(&cases().cases, Some("E"), check)
}

// THE ONE COMPARABLE UNIT (wave50-cross.md T1 / C2; lane w51-adapters): "CONFORMANCE replayed R failed F" for this
// test binary. R = the shared cases it replayed (an E record, an F record, an S record, an M case), each counted once
// however many tests replay it; F = those with a failure. libtest has no end-of-binary hook and runs the tests in
// parallel, so every test that replays cases prints what ITS cases ADDED to the binary's two sets (`conf_note`): the
// lines of all tests sum to the binary's distinct counts (tools/ops/adapter_tests_job.sh sums them), on success and on
// failure alike (`conf_line` writes to stdout itself: libtest captures a passing test's print!).
static CONF: std::sync::Mutex<(std::collections::BTreeSet<String>, std::collections::BTreeSet<String>)> =
    std::sync::Mutex::new((std::collections::BTreeSet::new(), std::collections::BTreeSet::new()));

thread_local! {
    /// Set by a check that did not replay its case (SKIPPED, a function's skip): `each` counts that case nowhere.
    static CONF_NOT_REPLAYED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The case this check is on was not replayed (SKIPPED, of another column).
fn conf_not_replayed() {
    CONF_NOT_REPLAYED.with(|c| c.set(true));
}

/// Case `id` replayed (`failed`: with a failure) in this binary's sets: what it added to each (0 or 1).
fn conf_note(id: String, failed: bool) -> (usize, usize) {
    let mut sets = CONF.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let replayed = usize::from(sets.0.insert(id.clone()));
    let added_failed = if failed { usize::from(sets.1.insert(id)) } else { 0 };
    (replayed, added_failed)
}

fn conf_line(replayed: usize, failed: usize) {
    use std::io::Write;
    let _ = writeln!(std::io::stdout().lock(), "CONFORMANCE replayed {replayed} failed {failed}");
}

/// `unit`: the record kind the items are ("E", "F", "M"), counted for the one comparable unit by their index; None for
/// items that are no shared case (a specification's construction, a refusal by name).
fn each<T: Sync>(items: &'static [T], unit: Option<&str>, check: impl Fn(&'static T, &mut Vec<String>) + Sync) -> Vec<String> {
    let workers = std::env::var("MOJOLEARN_TEST_WORKERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
        .clamp(1, items.len().max(1));
    let next = AtomicUsize::new(0);
    let (added, added_failed) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let mut failures = Vec::new();
    std::thread::scope(|s| {
        let running: Vec<_> = (0..workers)
            .map(|_| {
                s.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(k) else { break };
                        let before = out.len();
                        CONF_NOT_REPLAYED.with(|c| c.set(false));
                        check(item, &mut out);
                        if let Some(u) = unit {
                            if !CONF_NOT_REPLAYED.with(std::cell::Cell::get) {
                                let (r, f) = conf_note(format!("{u} {k}"), out.len() > before);
                                added.fetch_add(r, Ordering::Relaxed);
                                added_failed.fetch_add(f, Ordering::Relaxed);
                            }
                        }
                    }
                    out
                })
            })
            .collect();
        for worker in running {
            match worker.join() {
                Ok(out) => failures.extend(out),
                Err(_) => failures.push("a worker panicked".to_owned()),
            }
        }
    });
    if unit.is_some() {
        conf_line(added.load(Ordering::Relaxed), added_failed.load(Ordering::Relaxed));
    }
    failures
}

#[test]
fn the_case_file_is_whole_and_of_the_crates_schema() {
    let c = cases();
    assert_eq!(c.schema_hash, mojolearn::SCHEMA_HASH);
    for (kind, got, want) in &c.records {
        println!("cases {kind} {got} (the header: {want})");
    }
    for (name, why) in c.skipped.iter().chain(&c.function_left) {
        println!("LEFT: {name}: {why}");
    }
}

#[test]
fn every_estimator_constructs_and_refuses_as_the_core_does() {
    report(each_case(|case, failures| {
        if let Err(e) = Estimator::new(&case.estimator, &params(case, None)) {
            failures.push(format!("{}: the defaults are refused: {e}", case.estimator));
            return;
        }
        let Some(r) = &case.refusal else { return }; // skip kind no_refusal: its other cases replay
        let p = params(case, Some((r.param.as_str(), value(&r.value))));
        let what = format!("{} {}={:?} at {}", case.estimator, r.param, r.value, r.stage);
        let got = if r.stage == "construct" {
            Estimator::new(&case.estimator, &p).map(|_| ())
        } else if gpu_only_here(case) {
            return; // its fit is refused for want of a GPU first (the_abi_6 test checks that refusal)
        } else {
            fit_case(case, &p).map(|_| ())
        };
        expect_refused(failures, &what, got, &r.text);
    }));
}

#[test]
fn every_specification_constructs_with_its_defaults() {
    // the record's "skip": spec (a GP kernel, a scorer: no fit): what the runner can replay is the construction
    report(each(&cases().construct_only, None, |(name, construct), failures| {
        if let Err(e) = Estimator::new(name, &construct_params(construct)) {
            failures.push(format!("{name}: its construct values are refused: {e}"));
        }
    }));
}

#[test]
fn an_estimator_the_c_path_does_not_serve_is_refused_by_name() {
    // the record's "skip": c_pending or unrouted: mojolearn_estimator_new_named refuses it before any parameter
    report(each(&cases().refused_by_name, None, |name, failures| {
        if Estimator::new(name, &Params::new()).is_ok() {
            failures.push(format!("{name}: made, and the library should refuse it by name"));
        }
    }));
}

fn shape(out: &Output) -> (usize, usize) {
    match out {
        Output::F32(m) => (m.rows(), m.cols()),
        Output::F64(m) => (m.rows(), m.cols()),
        Output::I32(m) => (m.rows(), m.cols()),
        Output::I64(m) => (m.rows(), m.cols()),
        Output::Labels(l) => (l.len(), 1),
        Output::Scalar(_) => (1, 1),
        Output::Fields(f) => (f.len(), 0),
    }
}

#[test]
fn the_abi_6_cases_unknown_fit_keyword_numeric_labels_target_axis() {
    // test-conformance.R:67-114
    report(each_case(|case, failures| {
        let est = &case.estimator;
        let fx = fixture(case);
        if gpu_only_here(case) {
            // the record's "gpu_only": constructed, its fit refused for want of a GPU, in words
            match fit_case(case, &params(case, None)) {
                Err(e) if e.text().contains("GPU") => {}
                other => failures.push(format!("{est}: fit on a CPU library gave {:?}, expected its GPU refusal", other.map(|_| ()))),
            }
            return;
        }
        let got = Estimator::new(est, &params(case, None))
            .and_then(|mut model| fit_by_form(case, &mut model, &Options::new().keyword("bogus", true)));
        expect_refused(failures, &format!("{est} fit(bogus=True)"), got, &case.unknown_keyword);
        if (case.labels || case.targets > 0) && !fits_matrix_x(case) {
            // (the C++ runner's note: GRU / LSTM / RNN classifiers take X of rank 3; was fitted on the matrix: "X
            // must be 3-D")
            println!("LEFT: {est}: its labels / target-axis cases fit and predict a matrix X, which its fit form (y only, label counts, or X of rank 3) does not take");
            return;
        }
        if case.labels {
            if let Err(e) = labels_case(case, fx) {
                failures.push(format!("{est}: numeric labels: {e}"));
            }
            if let Err(e) = text_labels_case(case, fx) {
                failures.push(format!("{est}: text labels: {e}"));
            }
        }
        if case.targets > 0 {
            if let Err(e) = targets_case(case, fx) {
                failures.push(format!("{est}: target axis: {e}"));
            }
        }
    }));
}

/// Numeric labels: the core encodes them, keeps classes_ and predicts them back (test-conformance.R:83-99).
fn labels_case(case: &Case, fx: &'static Fixture) -> Result<(), String> {
    let est = &case.estimator;
    let x = x_of(fx);
    let labels: Vec<f64> = fx.y_codes.iter().map(|&c| f64::from(c) * 10.0).collect();
    let mut m = Estimator::new(est, &params(case, None)).map_err(|e| e.to_string())?;
    m.fit(x, Some(Target::from(&labels)), &Options::new()).map_err(|e| e.to_string())?;
    match m.attribute("classes_").map_err(|e| e.to_string())? {
        Attribute::Labels(Labels::F64(c)) if c == [0.0, 10.0] => {}
        other => return Err(format!("classes_ is {other:?}, expected [0, 10]")),
    }
    let p = match m.call("predict", x, None, &Options::new()).map_err(|e| e.to_string())? {
        Output::Labels(Labels::F64(p)) => p,
        other => return Err(format!("predict gave {other:?}, expected float labels")),
    };
    if p.len() != fx.rows || !p.iter().all(|v| *v == 0.0 || *v == 10.0) {
        return Err(format!("predict gave {p:?}, expected labels in {{0, 10}}"));
    }
    if m.has_method("score") {
        let expected = p.iter().zip(&labels).filter(|(a, b)| a == b).count() as f64 / p.len() as f64;
        match m.call("score", x, Some(Target::from(&labels)), &Options::new()).map_err(|e| e.to_string())? {
            Output::Scalar(s) if (s - expected).abs() <= 1e-12 => {}
            other => return Err(format!("score gave {other:?}, expected {expected}")),
        }
    } else {
        let text = format!("AttributeError: '{est}' object has no attribute 'score'");
        match m.call("score", x, Some(Target::from(&labels)), &Options::new()) {
            Err(e) if e.text().contains(&text) => {}
            other => return Err(format!("score gave {other:?}, expected the refusal {text:?}")),
        }
    }
    Ok(())
}

/// The text label of class code c, and the classes_ the core must answer for the first k of them: Python's str order,
/// by code point ("B" 0x42 < "a" 0x61 < "b" 0x62 < "é" 0xC3 0xA9), written out, not computed here.
const TEXT_LABELS: [&str; 4] = ["b", "B", "é", "a"];
const TEXT_CLASSES: [&[&str]; 5] = [&[], &["b"], &["B", "b"], &["B", "b", "é"], &["B", "a", "b", "é"]];

/// Text labels (capi/mojolearn_core.h "THE LABELS RULE"): fit on strings, classes_ in Python's order, predict gives
/// the strings, score takes them, and a save / restore (through bytes) predicts the same strings.
fn text_labels_case(case: &Case, fx: &'static Fixture) -> Result<(), String> {
    let est = &case.estimator;
    let x = x_of(fx);
    // up to four classes: the mixed-case and UTF-8 labels above, their order written out; more classes: "c000",
    // "c001", ... (zero-padded decimal, so code-point order IS the code order: a derivation, nothing sorted here)
    let (names, expected): (Vec<String>, Vec<String>) = match TEXT_CLASSES.get(fx.classes) {
        Some(written) => (
            TEXT_LABELS.iter().take(fx.classes).map(|s| (*s).to_owned()).collect(),
            written.iter().map(|s| (*s).to_owned()).collect(),
        ),
        None => {
            let names: Vec<String> = (0..fx.classes).map(|c| format!("c{c:03}")).collect();
            (names.clone(), names)
        }
    };
    let strings: Vec<&str> = fx.y_codes.iter().map(|&c| names.get(c as usize).map_or("?", String::as_str)).collect();
    let y = PackedText::new(&strings).map_err(|e| e.to_string())?;
    let mut m = Estimator::new(est, &params(case, None)).map_err(|e| e.to_string())?;
    m.fit(x, Some(Target::from(&y)), &Options::new()).map_err(|e| e.to_string())?;
    match m.attribute("classes_").map_err(|e| e.to_string())? {
        Attribute::Labels(Labels::Text(c)) if c.iter().eq(expected.iter().map(String::as_str)) => {}
        other => return Err(format!("classes_ is {other:?}, expected {expected:?}")),
    }
    let p = match m.call("predict", x, None, &Options::new()).map_err(|e| e.to_string())? {
        Output::Labels(Labels::Text(p)) => p,
        other => return Err(format!("predict gave {other:?}, expected text labels")),
    };
    if p.len() != fx.rows || !p.iter().all(|l| expected.iter().any(|e| e == l)) {
        return Err(format!("predict gave {:?}, expected labels in {expected:?}", p.to_vec()));
    }
    if m.has_method("score") {
        let hits = p.iter().zip(&strings).filter(|(a, b)| a == *b).count() as f64 / p.len() as f64;
        match m.call("score", x, Some(Target::from(&y)), &Options::new()).map_err(|e| e.to_string())? {
            Output::Scalar(s) if (s - hits).abs() <= 1e-12 => {}
            other => return Err(format!("score gave {other:?}, expected {hits}")),
        }
    }
    let bytes = m.to_saved_state().and_then(|s| s.to_bytes()).map_err(|e| format!("save: {e}"))?;
    let r = SavedState::from_bytes(&bytes).and_then(|s| s.restore()).map_err(|e| format!("restore: {e}"))?;
    match r.call("predict", x, None, &Options::new()).map_err(|e| e.to_string())? {
        Output::Labels(Labels::Text(q)) if q == p => Ok(()),
        other => Err(format!("the restored model's predict gave {other:?}, expected {:?}", p.to_vec())),
    }
}

/// A target axis: y of two columns is fitted; it gives predictions of two columns where the estimator has predict, and
/// one intercept per target where it has intercept_ (test-conformance.R:100-112).
fn targets_case(case: &Case, fx: &'static Fixture) -> Result<(), String> {
    let est = &case.estimator;
    let x = x_of(fx);
    let mut y2 = Vec::with_capacity(fx.rows * 2);
    for &v in &fx.y {
        y2.push(v);
        y2.push(2.0 * v);
    }
    let y = MatrixView::new(&y2, fx.rows, 2).map_err(|e| e.to_string())?;
    let mut m = Estimator::new(est, &params(case, None)).map_err(|e| e.to_string())?;
    m.fit(x, Some(Target::from(y)), &Options::new()).map_err(|e| e.to_string())?;
    // one prediction column per target where the estimator has a predict (the core's answer: has_method asks
    // mojolearn_estimator_method): `targets` is set from the fit's y alone, and UMAP's supervised fit takes a target
    // axis with no predict, as in Python
    if m.has_method("predict") {
        let p = m.call("predict", x, None, &Options::new()).map_err(|e| e.to_string())?;
        if shape(&p) != (fx.rows, 2) {
            return Err(format!("predict is {:?}, expected ({}, 2)", shape(&p), fx.rows));
        }
    }
    if m.has_attribute("intercept_") {
        let n = match m.attribute("intercept_").map_err(|e| e.to_string())? {
            Attribute::F32(a) => a.as_slice().len(),
            Attribute::F64(a) => a.as_slice().len(),
            other => return Err(format!("intercept_ is {other:?}")),
        };
        if n != 2 {
            return Err(format!("intercept_ has {n} values, expected 2"));
        }
    } else {
        let text = format!("AttributeError: '{est}' object has no attribute 'intercept_'");
        match m.attribute("intercept_") {
            Err(e) if e.text().contains(&text) => {}
            other => return Err(format!("intercept_ gave {other:?}, expected the refusal {text:?}")),
        }
    }
    Ok(())
}

#[test]
fn the_abi_7_cases_column_device_mode_digest() {
    // test-conformance.R:138-188
    let col = match column() {
        Ok(c) => c,
        Err(e) => panic!("column: {e}"),
    };
    report(each_case(|case, failures| {
        let est = &case.estimator;
        let fits = !gpu_only_here(case); // a GPU-only fit on a CPU library is refused (the_abi_6 test checks it)
        if case.digest && fits {
            let a = fit_case(case, &params(case, None)).and_then(|m| m.digest());
            if col.mode == Mode::Fast {
                // a fast library's model has no digest, in digest_'s words (fast promises no identical bits)
                match a {
                    Err(e) if e.text().contains("digest_ exists in identical mode only") => {}
                    other => failures.push(format!("{est} digest: {other:?}, expected digest_'s fast-mode refusal")),
                }
            } else {
                let b = fit_case(case, &params(case, None)).and_then(|m| m.digest());
                match (a, b) {
                    (Ok(a), Ok(b)) if a.len() == 64 && a.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()) && a == b => {}
                    (a, b) => failures.push(format!("{est}: digests {a:?} and {b:?}, expected one 64-hex-digit string")),
                }
            }
        }
        if let Some(d) = &case.device {
            let own = params(case, Some((d.param.as_str(), Value::from(col.device.as_str()))));
            if let Err(e) = Estimator::new(est, &own) {
                failures.push(format!("{est}: {}={} refused: {e}", d.param, col.device.as_str()));
            }
            let (other, text, served) = match col.device {
                Device::Cpu => ("gpu", &d.on_cpu, d.cpu_served),
                Device::Gpu => ("cpu", &d.on_gpu, d.gpu_served),
            };
            let bad = params(case, Some((d.param.as_str(), Value::from(other))));
            if served {
                // wave 6 decision 8: the other column's device is served here (forwarded): made and fitted
                if fits {
                    if let Err(e) = fit_case(case, &bad) {
                        failures.push(format!("{est}: {}={other} is served on this library, but refused: {e}", d.param));
                    }
                } else if let Err(e) = Estimator::new(est, &bad) {
                    failures.push(format!("{est}: {}={other} is served on this library, but refused: {e}", d.param));
                }
            } else {
                let got = if d.stage == "construct" {
                    Estimator::new(est, &bad).map(|_| ())
                } else {
                    fit_case(case, &bad).map(|_| ())
                };
                if d.stage == "construct" || fits {
                    expect_refused(failures, &format!("{est} {}={other}", d.param), got, text);
                }
            }
        }
        if let Some(md) = case.mode.as_ref().filter(|_| fits) {
            let other = match col.mode {
                Mode::Fast => Mode::Identical,
                Mode::Identical => Mode::Fast,
            };
            let p = params(case, Some((md.param.as_str(), Value::from(other.as_str()))));
            let got = fit_case(case, &p).map(|_| ());
            if col.mode == Mode::Fast {
                expect_refused(failures, &format!("{est} {}=identical", md.param), got, &md.on_fast);
            } else if let Err(e) = got {
                // an identical library answers `fast` with its identical kernels, on every platform: the fit runs
                failures.push(format!("{est}: {}=fast refused on an identical library: {e}", md.param));
            }
        }
    }));
}

/// A case array as the typed buffer its dtype word names (the case data are numbers; the call borrows the buffer).
enum CaseArray {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    // ABI 11, THE ONE dtype table (the case's numbers; complex as (re, im) parts)
    U8(Vec<u8>),
    U32(Vec<u32>),
    I8(Vec<i8>),
    C64(Vec<[f32; 2]>),
    C128(Vec<[f64; 2]>),
    // lane r8-cpp-rust: bfloat16 as its raw bits (the case's integers, as the C stores them) and BOOL as bytes 0 / 1
    Bf16(Vec<Bf16>),
    // lane w10-glcm: float16 as its bits (the case's values encoded once, f16_bits)
    F16(Vec<F16>),
    Bool(Vec<bool>),
    Text(PackedText),
    // lane arrow-y: int64 nanoseconds, passed as datetimes (ArrayRef::datetimes, rank 1)
    DateTime(DateTimes),
}

impl CaseArray {
    fn of(a: &FnArray) -> Result<CaseArray, Error> {
        // the case's integers are written as JSON numbers: `as` reads them back exactly
        Ok(match a.dtype.as_str() {
            "F32" => CaseArray::F32(a.data.iter().map(|&v| v as f32).collect()),
            "I32" => CaseArray::I32(a.data.iter().map(|&v| v as i32).collect()),
            "I64" => CaseArray::I64(a.data.iter().map(|&v| v as i64).collect()),
            "U8" => CaseArray::U8(a.data.iter().map(|&v| v as u8).collect()),
            "U32" => CaseArray::U32(a.data.iter().map(|&v| v as u32).collect()),
            "I8" => CaseArray::I8(a.data.iter().map(|&v| v as i8).collect()),
            "C64" => CaseArray::C64(a.data.chunks_exact(2).map(|p| [p[0] as f32, p[1] as f32]).collect()),
            "C128" => CaseArray::C128(a.data.chunks_exact(2).map(|p| [p[0], p[1]]).collect()),
            "BF16" => CaseArray::Bf16(a.data.iter().map(|&v| Bf16(v as u16)).collect()),
            "F16" => CaseArray::F16(a.data.iter().map(|&v| F16(f16_bits(v))).collect()),
            "BOOL" => CaseArray::Bool(a.data.iter().map(|&v| v != 0.0).collect()),
            "TEXT" => CaseArray::Text(PackedText::new(&a.texts)?),
            "DATETIME_NS" => CaseArray::DateTime(DateTimes::from_nanoseconds(a.data.iter().map(|&v| v as i64).collect())),
            _ => CaseArray::F64(a.data.clone()),
        })
    }

    fn view<'a>(&'a self, a: &'a FnArray) -> Result<ArrayRef<'a>, Error> {
        // the case's extents (rank 0 .. 8), else its rows x cols view. One named array, sliced: a temporary in an `if`
        // branch outlives the `let` only from Rust 1.79 (rust-version is 1.77)
        let extents = [a.rows, a.cols];
        let shape: &[usize] = if a.has_shape {
            &a.shape
        } else if a.cols == 0 {
            &extents[..1]
        } else {
            &extents[..]
        };
        match self {
            CaseArray::F32(v) => ArrayRef::new(v, shape),
            CaseArray::F64(v) => ArrayRef::new(v, shape),
            CaseArray::I32(v) => ArrayRef::new(v, shape),
            CaseArray::I64(v) => ArrayRef::new(v, shape),
            CaseArray::U8(v) => ArrayRef::of(v, shape),
            CaseArray::U32(v) => ArrayRef::of(v, shape),
            CaseArray::I8(v) => ArrayRef::of(v, shape),
            CaseArray::C64(v) => ArrayRef::of(v, shape),
            CaseArray::C128(v) => ArrayRef::of(v, shape),
            CaseArray::Bf16(v) => ArrayRef::of(v, shape),
            CaseArray::F16(v) => ArrayRef::of(v, shape),
            CaseArray::Bool(v) => ArrayRef::bools(v, shape),
            // a TEXT array: rank 1, its values (header: "rank 1 [values]")
            CaseArray::Text(t) => Ok(ArrayRef::from(t)),
            CaseArray::DateTime(d) => Ok(ArrayRef::datetimes(d)),
        }
    }
}

/// The function called with the case's arrays and values (plus `extra`, a keyword or the refused value).
fn call_case(path: &str, case: Option<&FnCase>, extra: Option<(&str, Value)>) -> Result<Outputs, Error> {
    let arrays = case.map_or(&[][..], |c| &c.arrays[..]);
    let owned: Vec<CaseArray> = arrays.iter().map(CaseArray::of).collect::<Result<_, Error>>()?;
    let views = arrays.iter().zip(&owned).map(|(a, o)| Ok((a.key.as_str(), o.view(a)?))).collect::<Result<Vec<_>, Error>>()?;
    let mut values: Vec<(&str, Value)> =
        case.map(|c| c.values.iter().map(|(k, v)| (k.as_str(), value(v))).collect()).unwrap_or_default();
    if let Some(extra) = extra {
        // (audit r8-cpp-rust: the stated refusal's param REPLACES the case's own value of it, as the C++ runner sets it;
        // it was given twice when the case gives it, as the verify values give mc_barrier's flag)
        values.retain(|(k, _)| *k != extra.0);
        values.push(extra);
    }
    call_function(path, &views, &values)
}

/// An output's elements as numbers (a scalar is one).
fn numbers(out: &FunctionOutput) -> Vec<f64> {
    match out {
        FunctionOutput::Scalar(v) => vec![*v],
        // ABI 11: U32 / I8 / C64 / C128 are held as bytes: decoded by the crate's typed readers (complex as its
        // (re, im) parts, the case's form)
        FunctionOutput::Array(a) if a.u32s().is_some() => a.u32s().unwrap_or_default().iter().map(|&x| f64::from(x)).collect(),
        FunctionOutput::Array(a) if a.i8s().is_some() => a.i8s().unwrap_or_default().iter().map(|&x| f64::from(x)).collect(),
        // (lane w22-tools: I16 / U16 / U64, held as bytes since lane w20-forms, by their typed readers; were compared
        // byte by byte; a u64 above 2^53 rounds, as the case's JSON number does)
        FunctionOutput::Array(a) if a.i16s().is_some() => a.i16s().unwrap_or_default().iter().map(|&x| f64::from(x)).collect(),
        FunctionOutput::Array(a) if a.u16s().is_some() => a.u16s().unwrap_or_default().iter().map(|&x| f64::from(x)).collect(),
        FunctionOutput::Array(a) if a.u64s().is_some() => a.u64s().unwrap_or_default().iter().map(|&x| x as f64).collect(),
        FunctionOutput::Array(a) if a.complex64().is_some() => {
            a.complex64().unwrap_or_default().iter().flat_map(|p| [f64::from(p[0]), f64::from(p[1])]).collect()
        }
        FunctionOutput::Array(a) if a.complex128().is_some() => {
            a.complex128().unwrap_or_default().iter().flat_map(|p| [p[0], p[1]]).collect()
        }
        // lane r8-cpp-rust: a BF16 output (held as its bytes) is its raw 16-bit words, as the case states them and the C
        // runner compares them (it read each byte as a number)
        FunctionOutput::Array(a) if a.dtype() == mojolearn_sys::MOJOLEARN_DTYPE_BF16 => match a.data() {
            ArrayData::U8(v) => v.chunks_exact(2).map(|p| f64::from(u16::from_ne_bytes([p[0], p[1]]))).collect(),
            _ => Vec::new(),
        },
        FunctionOutput::Array(a) => match a.data() {
            ArrayData::F32(v) => v.iter().map(|&x| f64::from(x)).collect(),
            ArrayData::F64(v) => v.clone(),
            ArrayData::I32(v) => v.iter().map(|&x| f64::from(x)).collect(),
            ArrayData::I64(v) => v.iter().map(|&x| x as f64).collect(),
            ArrayData::U8(v) => v.iter().map(|&x| f64::from(x)).collect(),
        },
        // a TEXT field has no numbers (`same_bits` compares texts as texts below)
        // (adapters4: a fields-by-key output's fields are compared field by field by `same_bits`)
        FunctionOutput::Texts(_) | FunctionOutput::Text(_) | FunctionOutput::Fields(_) => Vec::new(),
        // lane adapters-thin: a nested list's / tuple's items (a split's parts, a container's items) in order
        FunctionOutput::List(parts) | FunctionOutput::Tuple(parts) => parts.iter().flat_map(numbers).collect(),
        FunctionOutput::Map(m) => m.iter().flat_map(|(_, o)| numbers(o)).collect(),
        FunctionOutput::Sparse(s) => s.data.clone(),
        FunctionOutput::None => Vec::new(),
        // lane forms-a round 2: a flag is its 0 / 1; states and a given object have no numbers (lane thin6-g1: Items /
        // Rows gone, a function output's container is the core's List / Tuple above)
        FunctionOutput::Bool(b) => vec![f64::from(u8::from(*b))],
        // (lane adopt-rust-mojo: an estimator a parameter holds, the caller's own StateRef: no numbers)
        FunctionOutput::States(_) | FunctionOutput::Given(_) | FunctionOutput::Estimator(_) => Vec::new(),
    }
}

/// The same outputs, bit for bit: the same names in the same order, the same shapes and the same element bits (a NaN
/// output equals itself; `==` on the outputs would call two identical NaN outputs different).
fn same_bits(a: &Outputs, b: &Outputs) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|((na, oa), (nb, ob))| na == nb && same_output(oa, ob))
}

/// Two calls of function `path`: the same bits (same_bits), save its state-handle outputs (registry::
/// STATE_HANDLE_OUTPUTS, the manifest's handle_family), which the dynamic call answers as a plain word, a NEW state
/// each call: present in both is the same answer (was compared: lm_corpus.prepare's corpus, compute_propensity_score's
/// p_model "the same call twice gave ...").
fn same_answer(path: &str, a: &Outputs, b: &Outputs) -> bool {
    let handle = |n: &str| registry::STATE_HANDLE_OUTPUTS.iter().any(|&(p, o)| p == path && o == n);
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|((na, oa), (nb, ob))| na == nb && (handle(na) || same_output(oa, ob)))
}

/// One output of two equal calls, bit for bit. Audit r8-cpp-rust: a nested List / Tuple / Map, a Bool, a None, a
/// Sparse, a Given and a States output fell to "different" (round 8's one "same call twice" line was lm_corpus.prepare,
/// whose TokenizedCorpus is a NEW state each call). NEW states are distinct objects by design, as Python's two calls
/// return two objects: the same count of them is the same answer (the C runner compares only expected outputs).
fn same_output(oa: &FunctionOutput, ob: &FunctionOutput) -> bool {
    let shapes = match (oa, ob) {
        (FunctionOutput::Array(x), FunctionOutput::Array(y)) => x.shape() == y.shape() && x.dtype() == y.dtype(),
        (FunctionOutput::Scalar(_), FunctionOutput::Scalar(_)) => true,
        (FunctionOutput::Texts(x), FunctionOutput::Texts(y)) => x == y,
        (FunctionOutput::Text(x), FunctionOutput::Text(y)) => x == y,
        (FunctionOutput::Fields(x), FunctionOutput::Fields(y)) | (FunctionOutput::Map(x), FunctionOutput::Map(y)) => {
            return same_bits(x, y);
        }
        (FunctionOutput::List(x), FunctionOutput::List(y)) | (FunctionOutput::Tuple(x), FunctionOutput::Tuple(y)) => {
            return x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same_output(p, q));
        }
        (FunctionOutput::Sparse(x), FunctionOutput::Sparse(y)) => {
            x.rows == y.rows && x.cols == y.cols && x.indptr == y.indptr && x.indices == y.indices
        }
        (FunctionOutput::None, FunctionOutput::None) => true,
        (FunctionOutput::Bool(x), FunctionOutput::Bool(y)) => x == y,
        (FunctionOutput::Given(x), FunctionOutput::Given(y)) => x == y,
        (FunctionOutput::Estimator(x), FunctionOutput::Estimator(y)) => x == y,
        (FunctionOutput::States(x), FunctionOutput::States(y)) => return x.len() == y.len(),
        _ => false,
    };
    let (va, vb) = (numbers(oa), numbers(ob));
    shapes && va.len() == vb.len() && va.iter().zip(&vb).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The MOJOLEARN_DTYPE_* word of a case dtype name (gen_function_schema.py CASE_C_TYPES' words).
fn dtype_word(name: &str) -> Option<i64> {
    use mojolearn_sys as sys;
    Some(match name {
        "F32" => sys::MOJOLEARN_DTYPE_F32,
        "F64" => sys::MOJOLEARN_DTYPE_F64,
        "I32" => sys::MOJOLEARN_DTYPE_I32,
        "I64" => sys::MOJOLEARN_DTYPE_I64,
        "U8" => sys::MOJOLEARN_DTYPE_U8,
        "TEXT" => sys::MOJOLEARN_DTYPE_TEXT,
        "BF16" => sys::MOJOLEARN_DTYPE_BF16,
        "F16" => sys::MOJOLEARN_DTYPE_F16,
        "BOOL" => sys::MOJOLEARN_DTYPE_BOOL,
        "U32" => sys::MOJOLEARN_DTYPE_U32,
        "I8" => sys::MOJOLEARN_DTYPE_I8,
        "C64" => sys::MOJOLEARN_DTYPE_C64,
        "C128" => sys::MOJOLEARN_DTYPE_C128,
        "DATETIME_NS" => sys::MOJOLEARN_DTYPE_DATETIME_NS,
        _ => return None,
    })
}

/// How many of the function's arrays the core describes as required (mojolearn_function_array's optional word 0).
fn required_arrays(path: &str) -> Result<usize, String> {
    use mojolearn_sys as sys;
    let name = std::ffi::CString::new(path).map_err(|e| e.to_string())?;
    let (mut id, mut n_params, mut n_arrays, mut n_outputs, mut devices, mut modes, mut flags) = (0i64, 0, 0, 0, 0, 0, 0);
    // SAFETY: `name` is a live NUL-ended C string and every output pointer is a live local, for the call only
    let found = unsafe { sys::mojolearn_function_find(name.as_ptr(), &mut id) };
    // SAFETY: as above
    let described = unsafe {
        sys::mojolearn_function_describe(id, &mut n_params, &mut n_arrays, &mut n_outputs, &mut devices, &mut modes, &mut flags)
    };
    if found != 0 || described != 0 {
        return Err(format!("{path}: the core does not describe it"));
    }
    let mut buf: Vec<std::os::raw::c_char> = vec![0; 1024];
    let mut n = 0;
    for k in 0..n_arrays {
        let (mut dtypes, mut rank, mut optional) = (0i64, 0i64, 0i64);
        // SAFETY: `buf` holds 1024 bytes, its length passed as the cap; the outputs are live locals
        let rc = unsafe { sys::mojolearn_function_array(id, k, buf.as_mut_ptr(), 1024, &mut dtypes, &mut rank, &mut optional) };
        if rc != 0 {
            return Err(format!("{path}: array {k} is not described"));
        }
        if optional == 0 {
            n += 1;
        }
    }
    Ok(n)
}

/// tolerance 0 is the same bits (NaN where NaN is expected); else within the tolerance.
fn close(got: f64, want: f64, tolerance: f64) -> bool {
    if want.is_nan() {
        return got.is_nan();
    }
    if tolerance == 0.0 {
        got.to_bits() == want.to_bits() || got == want
    } else {
        (got - want).abs() <= tolerance
    }
}

#[test]
fn every_served_function_replays_its_cases_refusals_and_unknown_keyword() {
    // each case's values and arrays, then its expected outputs (tolerance 0: the same bits) or its exact refusal; the
    // same call twice gives the same outputs; the schema's refusal and the unknown keyword in the function's words,
    // with the first case's arrays where the function requires arrays (a function with required arrays and no case
    // owes one: owes_case, its C smoke covers it)
    let failures = each(&cases().functions, Some("F"), |f, failures| {
        if f.skip.is_some() {
            conf_not_replayed();
            return;
        }
        // lane r8-cpp-rust: a case of another column is not replayed (the C runner's case_skip: "gpu" cases on a CPU
        // column); an unknown column word fails
        let col = match column() {
            Ok(c) => c,
            Err(e) => {
                failures.push(format!("{}: the library's column: {e}", f.path));
                return;
            }
        };
        let mut here = Vec::new();
        for (k, case) in f.cases.iter().enumerate() {
            match member_cases::column_matches(&case.column, &col) {
                Some(true) => here.push((k, case)),
                // (audit r8-cpp-rust: counted and printed below, never silent)
                Some(false) => {
                    FUNCTION_CASES_OTHER_COLUMN.fetch_add(1, Ordering::Relaxed);
                }
                None => failures.push(format!("{} case {k}: a column word {:?} this runner does not know", f.path, case.column)),
            }
        }
        for &(k, case) in &here {
            let what = format!("{} case {k} ({})", f.path, case.source);
            let got = call_case(&f.path, Some(case), None);
            if let Some(text) = &case.refusal {
                expect_refused(failures, &what, got.map(|_| ()), text);
                continue;
            }
            let out = match got {
                Ok(out) => out,
                Err(e) => {
                    failures.push(format!("{what}: refused: {e}"));
                    continue;
                }
            };
            for x in &case.expect {
                match member_cases::named_output(&out, &x.name).as_deref() {
                    None => failures.push(format!("{what}: no output {}", x.name)),
                    // ABI 11 (THE ONE LIST row 5): a TEXT field compared exactly, as the C smoke compares it (its
                    // first value, up to its NUL)
                    // lane mrun2-g1 (function_smoke.c, lane cases2): a TEXT field holding the substring, its values' NULs
                    // read as newlines (every value, each followed by one)
                    Some(o) if x.contains.is_some() => {
                        let joined: Option<String> = match o {
                            FunctionOutput::Texts(t) => Some(t.iter().fold(String::new(), |mut j, s| {
                                j.push_str(s);
                                j.push('\n');
                                j
                            })),
                            FunctionOutput::Text(t) => Some(format!("{t}\n")),
                            _ => None,
                        };
                        let want = x.contains.as_deref().unwrap_or("");
                        if !joined.as_deref().is_some_and(|j| j.contains(want)) {
                            failures.push(format!("{what}: {} is {joined:?}, expected a text holding {want:?}", x.name));
                        }
                    }
                    Some(o) if x.text.is_some() => {
                        let got = match o {
                            FunctionOutput::Texts(t) => t.first().map(String::as_str),
                            FunctionOutput::Text(t) => Some(t.as_str()),
                            _ => None,
                        };
                        if got != x.text.as_deref() {
                            failures.push(format!("{what}: {} is {o:?}, expected the text {:?}", x.name, x.text));
                        }
                    }
                    Some(o) => {
                        if let (Some(want), FunctionOutput::Array(a)) = (&x.dtype, o) {
                            if dtype_word(want) != Some(a.dtype()) {
                                failures.push(format!("{what}: {} has dtype {}, expected {want}", x.name, a.dtype()));
                            }
                        }
                        if let (Some(want), FunctionOutput::Array(a)) = (&x.shape, o) {
                            if a.shape() != &want[..] {
                                failures.push(format!("{what}: {} has shape {:?}, expected {want:?}", x.name, a.shape()));
                            }
                        }
                        let got = numbers(o);
                        let ok = got.len() == x.values.len()
                            && got.iter().zip(&x.values).all(|(&g, &w)| close(g, w, x.tolerance));
                        if !ok {
                            failures.push(format!("{what}: {} is {got:?}, expected {:?} (tolerance {})", x.name, x.values, x.tolerance));
                        }
                    }
                }
            }
            if f.twice {
                match call_case(&f.path, Some(case), None) {
                    Ok(again) if same_answer(&f.path, &again, &out) => {}
                    other => failures.push(format!("{what}: the same call twice gave {other:?}")),
                }
            }
        }
        // the arrays of the first case of this column that SUCCEEDS (a refused case's own values would be refused
        // first, in other words), as the C++ runner takes them
        let succeeding = here.iter().map(|&(_, c)| c).find(|c| c.refusal.is_none());
        // audit r8-cpp-rust: with no succeeding case, the function's other values come from a refused case of this
        // column refused in the stated refusal's very words (its values reach that check: forecast_arima's estimator,
        // require_vocabulary's tokenizer, verify_install_reference's produced), else from the verify lane's values (a
        // succeeding call: cheby1 / cheby2, mc_barrier / mc_american), so the stated refusal is compared, not LEFT
        let first = succeeding
            .or_else(|| {
                let text = f.refusal.as_ref().map(|r| r.text.as_str())?;
                here.iter().map(|&(_, c)| c).find(|c| c.refusal.as_deref() == Some(text))
            })
            .or(f.verify_base.as_ref());
        if first.is_none() {
            match required_arrays(&f.path) {
                Ok(0) => {}
                Ok(_) => return, // owes_case: no arrays to call it with
                Err(e) => {
                    failures.push(e);
                    return;
                }
            }
        }
        let got = call_case(&f.path, first, Some(("bogus", Value::Bool(true)))).map(|_| ());
        expect_refused(failures, &format!("{} bogus=True", f.path), got, &f.unknown_keyword);
        if let Some(r) = &f.refusal {
            let got = call_case(&f.path, first, Some((r.param.as_str(), value(&r.value)))).map(|_| ());
            // lane r8-cpp-rust (as C++): with no succeeding case to give the function's other values, a function that
            // requires some is refused for them first (the core's order: keys, missing, then each param): that stated
            // refusal cannot be reached here and is LEFT with the core's words
            if first.is_none() {
                if let Err(e) = &got {
                    let words = e.text().to_string();
                    // (also a function this column does not run: its column refusal comes before any param)
                    let missing = words.contains("() missing ") && words.contains(" required ");
                    let other_column = words.contains("has no kernel on this library's column");
                    if (missing || other_column) && words != r.text {
                        println!("LEFT: {}: its stated refusal needs values no succeeding case gives ({words})", f.path);
                        SCHEMA_REFUSALS_LEFT.fetch_add(1, Ordering::Relaxed);
                        if !other_column && !SCHEMA_REFUSALS_LEFT_OK.contains(&f.path.as_str()) {
                            failures.push(format!(
                                "{}: its stated refusal was LEFT, and it is not one of the functions stated to have no \
                                 values that reach it (SCHEMA_REFUSALS_LEFT_OK)",
                                f.path
                            ));
                        }
                        return;
                    }
                }
            }
            expect_refused(failures, &format!("{} {}={:?}", f.path, r.param, r.value), got, &r.text);
        }
    });
    // audit r8-cpp-rust: the LEFT stated refusals counted and printed (each a listed function's or another column's)
    let left = SCHEMA_REFUSALS_LEFT.load(Ordering::Relaxed);
    println!("function stated refusals LEFT: {left} (each a listed function or another column's)");
    println!(
        "function cases of another column, not replayed here: {}",
        FUNCTION_CASES_OTHER_COLUMN.load(Ordering::Relaxed)
    );
    report(failures);
}

/// A fit on rows x outputs labels answers a list-form method's per-output form as one (n, k_j) part per output, k_j the
/// core's counts; the one-array form refuses that fit; one output gives one part, the whole. Each through the
/// generated `<method>_outputs` (the registry's SPLITS).
#[test]
fn a_split_method_answers_one_view_per_output() {
    let mut failures = Vec::new();
    // (the one comparable unit: the S records this test replayed)
    let (added, added_failed) = (std::cell::Cell::new(0usize), std::cell::Cell::new(0usize));
    let note = |id: String, failed: bool| {
        let (r, f) = conf_note(id, failed);
        added.set(added.get() + r);
        added_failed.set(added_failed.get() + f);
    };
    for (k, s) in cases().splits.iter().enumerate() {
        let (est, method) = (s.get("estimator").str_or(""), s.get("method").str_or(""));
        let what = format!("{est}.{method}");
        let Some(call) = registry::SPLITS.iter().find(|c| c.estimator == est && c.method == method) else {
            println!("LEFT: {what}: no Rust per-output form");
            continue;
        };
        let id = format!("S {k}");
        let before = failures.len();
        let (rows, cols, t) = (s.get("rows").usize(), s.get("cols").usize(), s.get("outputs").usize());
        let (Some(x), Some(y), Some(counts)) = (
            numbers_of(s.get("x"), false),
            numbers_of(s.get("y"), false),
            s.get("counts").items().iter().map(|c| c.int().and_then(|c| usize::try_from(c).ok())).collect::<Option<Vec<_>>>(),
        ) else {
            failures.push(format!("{what}: the S record's x, y or counts are no numbers"));
            note(id, true);
            continue;
        };
        if t == 0 || x.len() != rows * cols || y.len() != rows * t || counts.len() != t {
            failures.push(format!("{what}: the S record's x, y and counts do not match its rows, cols and outputs"));
            note(id, true);
            continue;
        }
        let first: Vec<f64> = (0..rows).map(|i| y[i * t]).collect();
        let run = || -> mojolearn::Result<Vec<String>> {
            let mut bad = Vec::new();
            let xv = MatrixView::new(&x, rows, cols)?;
            // a META's case is made from its nested base, handed over by reference (the core clones it)
            let nested = s.get("nested");
            let base = match nested.get("estimator").text() {
                Some(name) => Some(Estimator::new(name, &Params::new())?),
                None => None,
            };
            let params: Vec<(&str, Value)> =
                base.iter().map(|b| (nested.get("param").str_or(""), Value::from(b))).collect();
            let (parts, refused) = (call.call)(&params, xv, MatrixView::new(&y, rows, t)?)?;
            if !refused {
                bad.push(format!("{what}: the one-array form answered a fit of several outputs"));
            }
            if parts.len() != counts.len() {
                bad.push(format!("{what}: {} parts, want {}", parts.len(), counts.len()));
            }
            for (j, (r, c)) in parts.iter().enumerate() {
                if *r != rows || Some(c) != counts.get(j) {
                    bad.push(format!("{what}: part {j} is {r} x {c}"));
                }
            }
            if !s.has("whole") || s.get("whole").truthy() {
                let (whole, _) = (call.call)(&[], xv, MatrixView::new(&first, rows, 1)?)?;
                if whole.len() != 1 || whole[0] != (rows, counts[0]) {
                    bad.push(format!("{what}: one output gives {} parts", whole.len()));
                }
            }
            // (else a META fits a 2-D label matrix only: no one-output answer)
            Ok(bad)
        };
        match run() {
            Ok(bad) => failures.extend(bad),
            Err(e) => failures.push(format!("{what}: {e}")),
        }
        note(id, failures.len() > before);
    }
    conf_line(added.get(), added_failed.get());
    report(failures);
}
