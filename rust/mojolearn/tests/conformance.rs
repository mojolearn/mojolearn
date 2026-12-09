// SPDX-License-Identifier: Apache-2.0
//! Replays the language-neutral conformance cases (capi/tests/conformance.json and function_conformance.json, as Rust
//! data in tests/generated/conformance_cases.rs) through the crate's by-name API, as the R package's
//! tests/testthat/test-conformance.R replays them: every served estimator constructs with its defaults, one invalid
//! value per estimator is refused with the core's exact text at the stage Python refuses it, an unknown fit keyword
//! is refused in Python's words, numeric labels round-trip through the core, a target axis gives one output column
//! per target, and the column cases (digest, device, numeric mode) hold on the linked library.
//!
//! Each test collects every failing case and reports them together (one failure does not hide the next).

#[path = "generated/conformance_cases.rs"]
mod cases;

use std::sync::atomic::{AtomicUsize, Ordering};

use cases::{
    Case, CaseValue, Fixture, FnArray, FnCase, CASES, CONSTRUCT_ONLY, FIXTURES, FUNCTION_CASES, REFUSED_BY_NAME,
    SCHEMA_HASH,
};
use mojolearn::{
    call_function, column, ArrayData, ArrayRef, Attribute, Device, Error, Estimator, FunctionOutput, Labels, MatrixView,
    Mode, Options, Output, Outputs, PackedText, Params, SavedState, Target, Value,
};

/// True when the case's fit needs a GPU kernel and the linked library is a CPU column: its fit is refused in words
/// (conformance.json "gpu_only": IVFIndex), so the fit-based checks give way to that one refusal.
fn gpu_only_here(case: &Case) -> bool {
    case.gpu_only && column().map_or(true, |c| c.device == Device::Cpu)
}

fn fixture(case: &Case) -> &'static Fixture {
    match FIXTURES.iter().find(|f| f.name == case.fixture) {
        Some(f) => f,
        None => panic!("{}: no fixture {}", case.estimator, case.fixture),
    }
}

fn x_of(fx: &'static Fixture) -> MatrixView<'static, f64> {
    match MatrixView::new(fx.x, fx.rows, fx.cols) {
        Ok(x) => x,
        Err(e) => panic!("fixture {}: {e}", fx.name),
    }
}

fn value(v: &CaseValue) -> Value {
    match *v {
        CaseValue::Int(i) => Value::Int(i),
        CaseValue::Float(f) => Value::Float(f),
        CaseValue::Bool(b) => Value::Bool(b),
        CaseValue::Str(s) => Value::Text(repository_text(s)),
        CaseValue::None => Value::None,
        CaseValue::Numbers(n) => Value::Numbers(n.to_vec()),
        CaseValue::Array { data, cols } => Value::Array { data: data.to_vec(), cols },
        CaseValue::Texts(t) => Value::texts(t),
        CaseValue::Integers(i) => Value::integers(i),
    }
}

/// A case text naming a repository file or output directory ("src/..." or "build/...": lm_corpus.prepare's corpus,
/// rank file and cache in capi/tests/function_conformance.json) is relative to the repository root, and `cargo test`
/// runs in this crate's directory (rust/mojolearn, two levels below the root): it is resolved against the root
/// (parity-api audit, 2026-12-09; was: passed as it stood, a file the core could not open from rust/mojolearn).
fn repository_text(s: &str) -> String {
    if s.starts_with("src/") || s.starts_with("build/") {
        format!("{}/../../{s}", env!("CARGO_MANIFEST_DIR"))
    } else {
        s.to_owned()
    }
}

/// The case's construct values with `extra` added (`extra` wins), as test-conformance.R `case_params`.
fn params(case: &Case, extra: Option<(&str, Value)>) -> Params {
    let mut p = Params::new();
    for (k, v) in case.construct {
        p.set(k, value(v));
    }
    if let Some((k, v)) = extra {
        p.set(k, v);
    }
    p
}

/// y of the case's fit: class codes where fit takes them, the fixture's y where it takes y, else none
/// (test-conformance.R:36-42).
fn y_of(est: &Estimator, fx: &'static Fixture) -> Result<Option<Target<'static>>, Error> {
    let fit = est.method_info("fit")?;
    Ok(if fit.takes_class_codes() {
        Some(Target::codes(fx.y_codes, fx.classes))
    } else if fit.takes_y() {
        Some(Target::from(fx.y))
    } else {
        None
    })
}

fn fit_case(case: &Case, p: &Params) -> Result<Estimator, Error> {
    let mut est = Estimator::new(case.estimator, p)?;
    fit_by_form(case, &mut est, &Options::new())?;
    Ok(est)
}

/// The case's fit in its fit form (conformance.json "fit_form"): X and y; y alone (fit without X); X a column of ones
/// beside y (a label-count fit); y_column (no X, the fixture's y as rows x 1); y_pairs (X, and y rows x 2 float32: the
/// fixture's code, its y). Its fit keywords ("fit_keywords") join `options`; its "before_fit" method (an X-less
/// PARTIAL_FIT, by name) runs first.
fn fit_by_form(case: &Case, est: &mut Estimator, options: &Options<'_>) -> Result<(), Error> {
    let fx = fixture(case);
    if let Some(method) = case.before_fit {
        est.fit_method(method, None, None, &Options::new())?;
    }
    let options = case.fit_keywords.iter().fold(options.clone(), |o, (k, v)| o.keyword(k, value(v)));
    let options = &options;
    match case.fit_form {
        "y_only" => {
            let y = y_of(est, fx)?;
            est.fit_without_x(y, options)
        }
        "label_counts" => {
            let y = y_of(est, fx)?;
            let ones = vec![1.0f64; fx.rows];
            est.fit(MatrixView::new(&ones, fx.rows, 1)?, y, options)
        }
        "y_column" => est.fit_without_x(Some(Target::from(MatrixView::new(fx.y, fx.rows, 1)?)), options),
        "y_pairs" => {
            let pairs: Vec<f32> =
                fx.y_codes.iter().zip(fx.y).flat_map(|(&code, &y)| [code as f32, y as f32]).collect();
            est.fit(x_of(fx), Some(Target::from(MatrixView::new(&pairs, fx.rows, 2)?)), options)
        }
        _ => {
            let y = y_of(est, fx)?;
            est.fit(x_of(fx), y, options)
        }
    }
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
/// e.g. 4 on a laptop), each worker taking the next case; the crate's process lock serializes the calls of every kind
/// that is not free-threaded (header "THREADS"; construction and the schema reads take none). Returns every failure.
fn each_case(check: impl Fn(&'static Case, &mut Vec<String>) + Sync) -> Vec<String> {
    each(CASES, check)
}

fn each<T: Sync>(items: &'static [T], check: impl Fn(&'static T, &mut Vec<String>) + Sync) -> Vec<String> {
    let workers = std::env::var("MOJOLEARN_TEST_WORKERS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
        .clamp(1, items.len().max(1));
    let next = AtomicUsize::new(0);
    let mut failures = Vec::new();
    std::thread::scope(|s| {
        let running: Vec<_> = (0..workers)
            .map(|_| {
                s.spawn(|| {
                    let mut out = Vec::new();
                    while let Some(item) = items.get(next.fetch_add(1, Ordering::Relaxed)) {
                        check(item, &mut out);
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
    failures
}

#[test]
fn the_cases_are_of_the_crates_schema() {
    assert_eq!(SCHEMA_HASH, mojolearn::SCHEMA_HASH);
}

#[test]
fn every_estimator_constructs_and_refuses_as_the_core_does() {
    report(each_case(|case, failures| {
        if let Err(e) = Estimator::new(case.estimator, &params(case, None)) {
            failures.push(format!("{}: the defaults are refused: {e}", case.estimator));
            return;
        }
        let Some(r) = &case.refusal else { return }; // skip kind no_refusal: its other cases replay
        let p = params(case, Some((r.param, value(&r.value))));
        let what = format!("{} {}={:?} at {}", case.estimator, r.param, r.value, r.stage);
        let got = if r.stage == "construct" {
            Estimator::new(case.estimator, &p).map(|_| ())
        } else if gpu_only_here(case) {
            return; // its fit is refused for want of a GPU first (the_abi_6 test checks that refusal)
        } else {
            fit_case(case, &p).map(|_| ())
        };
        expect_refused(failures, &what, got, r.text);
    }));
}

#[test]
fn every_specification_constructs_with_its_defaults() {
    // conformance.json "skip": spec (a GP kernel, a scorer: no fit): what the runner can replay is the construction
    report(each(CONSTRUCT_ONLY, |name, failures| {
        if let Err(e) = Estimator::new(name, &Params::new()) {
            failures.push(format!("{name}: the defaults are refused: {e}"));
        }
    }));
}

#[test]
fn an_estimator_the_c_path_does_not_serve_is_refused_by_name() {
    // conformance.json "skip": c_pending or unrouted: mojolearn_estimator_new_named refuses it before any parameter
    report(each(REFUSED_BY_NAME, |name, failures| {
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
        let est = case.estimator;
        let fx = fixture(case);
        if gpu_only_here(case) {
            // conformance.json "gpu_only": constructed, its fit refused for want of a GPU, in words
            match fit_case(case, &params(case, None)) {
                Err(e) if e.text().contains("GPU") => {}
                other => failures.push(format!("{est}: fit on a CPU library gave {:?}, expected its GPU refusal", other.map(|_| ()))),
            }
            return;
        }
        let got = Estimator::new(est, &params(case, None))
            .and_then(|mut model| fit_by_form(case, &mut model, &Options::new().keyword("bogus", true)));
        expect_refused(failures, &format!("{est} fit(bogus=True)"), got, case.unknown_keyword);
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
    let est = case.estimator;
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
    let est = case.estimator;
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
    let bytes = m.save_state().and_then(|s| s.to_bytes()).map_err(|e| format!("save: {e}"))?;
    let r = SavedState::from_bytes(&bytes).and_then(|s| s.restore()).map_err(|e| format!("restore: {e}"))?;
    match r.call("predict", x, None, &Options::new()).map_err(|e| e.to_string())? {
        Output::Labels(Labels::Text(q)) if q == p => Ok(()),
        other => Err(format!("the restored model's predict gave {other:?}, expected {:?}", p.to_vec())),
    }
}

/// A target axis: y of two columns is fitted; it gives predictions of two columns where the estimator has predict, and
/// one intercept per target where it has intercept_ (test-conformance.R:100-112).
fn targets_case(case: &Case, fx: &'static Fixture) -> Result<(), String> {
    let est = case.estimator;
    let x = x_of(fx);
    let mut y2 = Vec::with_capacity(fx.rows * 2);
    for &v in fx.y {
        y2.push(v);
        y2.push(2.0 * v);
    }
    let y = MatrixView::new(&y2, fx.rows, 2).map_err(|e| e.to_string())?;
    let mut m = Estimator::new(est, &params(case, None)).map_err(|e| e.to_string())?;
    m.fit(x, Some(Target::from(y)), &Options::new()).map_err(|e| e.to_string())?;
    // one prediction column per target where the estimator has a predict (the core's answer: has_method asks
    // mojolearn_estimator_method): `targets` is set from the fit's y alone (tools/ops/gen_member_schema.py
    // admit_cases), and UMAP's supervised fit takes a target axis with no predict, as in Python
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
        let est = case.estimator;
        let fits = !gpu_only_here(case); // a GPU-only fit on a CPU library is refused (the_abi_6 test checks it)
        if case.digest && fits {
            let a = fit_case(case, &params(case, None)).and_then(|m| m.digest());
            if col.mode == Mode::Fast {
                // a fast library's model has no digest, in digest_'s words (fast promises no identical bits)
                // the case carries no text for it: the words of digest_'s refusal (test-conformance.R:155-158)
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
            let own = params(case, Some((d.param, Value::from(col.device.as_str()))));
            if let Err(e) = Estimator::new(est, &own) {
                failures.push(format!("{est}: {}={} refused: {e}", d.param, col.device.as_str()));
            }
            let (other, text) = match col.device {
                Device::Cpu => ("gpu", d.on_cpu),
                Device::Gpu => ("cpu", d.on_gpu),
            };
            let bad = params(case, Some((d.param, Value::from(other))));
            let got = if d.stage == "construct" {
                Estimator::new(est, &bad).map(|_| ())
            } else {
                fit_case(case, &bad).map(|_| ())
            };
            if d.stage == "construct" || fits {
                expect_refused(failures, &format!("{est} {}={other}", d.param), got, text);
            }
        }
        if let Some(md) = case.mode.as_ref().filter(|_| fits) {
            let other = match col.mode {
                Mode::Fast => Mode::Identical,
                Mode::Identical => Mode::Fast,
            };
            let p = params(case, Some((md.param, Value::from(other.as_str()))));
            let got = fit_case(case, &p).map(|_| ());
            if col.mode == Mode::Fast {
                expect_refused(failures, &format!("{est} {}=identical", md.param), got, md.on_fast);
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
    Text(PackedText),
}

impl CaseArray {
    fn of(a: &FnArray) -> Result<CaseArray, Error> {
        // the case's integers are written as JSON numbers: `as` reads them back exactly
        Ok(match a.dtype {
            "F32" => CaseArray::F32(a.data.iter().map(|&v| v as f32).collect()),
            "I32" => CaseArray::I32(a.data.iter().map(|&v| v as i32).collect()),
            "I64" => CaseArray::I64(a.data.iter().map(|&v| v as i64).collect()),
            "U8" => CaseArray::U8(a.data.iter().map(|&v| v as u8).collect()),
            "U32" => CaseArray::U32(a.data.iter().map(|&v| v as u32).collect()),
            "I8" => CaseArray::I8(a.data.iter().map(|&v| v as i8).collect()),
            "C64" => CaseArray::C64(a.data.chunks_exact(2).map(|p| [p[0] as f32, p[1] as f32]).collect()),
            "C128" => CaseArray::C128(a.data.chunks_exact(2).map(|p| [p[0], p[1]]).collect()),
            "TEXT" => CaseArray::Text(PackedText::new(a.texts)?),
            _ => CaseArray::F64(a.data.to_vec()),
        })
    }

    fn view<'a>(&'a self, a: &FnArray) -> Result<ArrayRef<'a>, Error> {
        // the case's extents (rank 0 .. 8), else its rows x cols view. One named array, sliced: a temporary in an `if`
        // branch outlives the `let` only from Rust 1.79 (rust-version is 1.77)
        let extents = [a.rows, a.cols];
        let shape = if !a.shape.is_empty() {
            a.shape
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
            // a TEXT array: rank 1, its values (header: "rank 1 [values]")
            CaseArray::Text(t) => Ok(ArrayRef::from(t)),
        }
    }
}

/// The function called with the case's arrays and values (plus `extra`, a keyword or the refused value).
fn call_case(path: &str, case: Option<&FnCase>, extra: Option<(&str, Value)>) -> Result<Outputs, Error> {
    let arrays = case.map_or(&[][..], |c| c.arrays);
    let owned: Vec<CaseArray> = arrays.iter().map(CaseArray::of).collect::<Result<_, Error>>()?;
    let views = arrays.iter().zip(&owned).map(|(a, o)| Ok((a.key, o.view(a)?))).collect::<Result<Vec<_>, Error>>()?;
    let mut values: Vec<(&str, Value)> =
        case.map(|c| c.values.iter().map(|(k, v)| (*k, value(v))).collect()).unwrap_or_default();
    if let Some(extra) = extra {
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
        FunctionOutput::Array(a) if a.complex64().is_some() => {
            a.complex64().unwrap_or_default().iter().flat_map(|p| [f64::from(p[0]), f64::from(p[1])]).collect()
        }
        FunctionOutput::Array(a) if a.complex128().is_some() => {
            a.complex128().unwrap_or_default().iter().flat_map(|p| [p[0], p[1]]).collect()
        }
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
        FunctionOutput::Items(items) => items.iter().map(item_number).collect(),
        FunctionOutput::Rows(rows) => rows.iter().flatten().map(item_number).collect(),
        // lane forms-a round 2: a flag is its 0 / 1; states and a given object have no numbers
        FunctionOutput::Bool(b) => vec![f64::from(u8::from(*b))],
        FunctionOutput::States(_) | FunctionOutput::Given(_) => Vec::new(),
    }
}

/// One container item as a number (lane forms-a).
fn item_number(item: &mojolearn::Item) -> f64 {
    match item {
        mojolearn::Item::Int(v) => *v as f64,
        mojolearn::Item::Float(v) => *v,
        mojolearn::Item::Bool(v) => f64::from(u8::from(*v)),
    }
}

/// The same outputs, bit for bit: the same names in the same order, the same shapes and the same element bits (a NaN
/// output equals itself; `==` on the outputs would call two identical NaN outputs different).
fn same_bits(a: &Outputs, b: &Outputs) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|((na, oa), (nb, ob))| {
            let shapes = match (oa, ob) {
                (FunctionOutput::Array(x), FunctionOutput::Array(y)) => x.shape() == y.shape(),
                (FunctionOutput::Scalar(_), FunctionOutput::Scalar(_)) => true,
                (FunctionOutput::Texts(x), FunctionOutput::Texts(y)) => x == y,
                (FunctionOutput::Text(x), FunctionOutput::Text(y)) => x == y,
                (FunctionOutput::Fields(x), FunctionOutput::Fields(y)) => same_bits(x, y),
                _ => false,
            };
            let (va, vb) = (numbers(oa), numbers(ob));
            na == nb
                && shapes
                && va.len() == vb.len()
                && va.iter().zip(&vb).all(|(x, y)| x.to_bits() == y.to_bits())
        })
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
        "U32" => sys::MOJOLEARN_DTYPE_U32,
        "I8" => sys::MOJOLEARN_DTYPE_I8,
        "C64" => sys::MOJOLEARN_DTYPE_C64,
        "C128" => sys::MOJOLEARN_DTYPE_C128,
        _ => return None,
    })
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
    // capi/tests/function_conformance.json, its cases INLINE (lane P3-W1B): each case's values and arrays, then its
    // expected outputs (tolerance 0: the same bits) or its exact refusal; the same call twice gives the same outputs;
    // the schema's refusal and the unknown keyword in the function's words, with the first case's arrays where the
    // function requires arrays (a function with required arrays and no case owes one: owes_case, its C smoke covers it)
    report(each(FUNCTION_CASES, |f, failures| {
        if f.skip.is_some() {
            return;
        }
        for (k, case) in f.cases.iter().enumerate() {
            let what = format!("{} case {k} ({})", f.path, case.source);
            let got = call_case(f.path, Some(case), None);
            if let Some(text) = case.refusal {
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
            for x in case.expect {
                match out.get(x.name) {
                    None => failures.push(format!("{what}: no output {}", x.name)),
                    // ABI 11 (THE ONE LIST row 5): a TEXT field compared exactly, as the C smoke compares it (its
                    // first value, up to its NUL)
                    Some(o) if x.text.is_some() => {
                        let got = match o {
                            FunctionOutput::Texts(t) => t.first().map(String::as_str),
                            FunctionOutput::Text(t) => Some(t.as_str()),
                            _ => None,
                        };
                        if got != x.text {
                            failures.push(format!("{what}: {} is {o:?}, expected the text {:?}", x.name, x.text));
                        }
                    }
                    Some(o) => {
                        if let (Some(want), FunctionOutput::Array(a)) = (x.dtype, o) {
                            if dtype_word(want) != Some(a.dtype()) {
                                failures.push(format!("{what}: {} has dtype {}, expected {want}", x.name, a.dtype()));
                            }
                        }
                        if let (Some(want), FunctionOutput::Array(a)) = (x.shape, o) {
                            if a.shape() != want {
                                failures.push(format!("{what}: {} has shape {:?}, expected {want:?}", x.name, a.shape()));
                            }
                        }
                        let got = numbers(o);
                        let ok = got.len() == x.values.len()
                            && got.iter().zip(x.values).all(|(&g, &w)| close(g, w, x.tolerance));
                        if !ok {
                            failures.push(format!("{what}: {} is {got:?}, expected {:?} (tolerance {})", x.name, x.values, x.tolerance));
                        }
                    }
                }
            }
            if f.twice {
                match call_case(f.path, Some(case), None) {
                    Ok(again) if same_bits(&again, &out) => {}
                    other => failures.push(format!("{what}: the same call twice gave {other:?}")),
                }
            }
        }
        let first = f.cases.first();
        if f.required_arrays > 0 && first.is_none() {
            return; // owes_case: no arrays to call it with
        }
        let got = call_case(f.path, first, Some(("bogus", Value::Bool(true)))).map(|_| ());
        expect_refused(failures, &format!("{} bogus=True", f.path), got, f.unknown_keyword);
        if let Some(r) = &f.refusal {
            let got = call_case(f.path, first, Some((r.param, value(&r.value)))).map(|_| ());
            expect_refused(failures, &format!("{} {}={:?}", f.path, r.param, r.value), got, r.text);
        }
    }));
}

/// Lane adapter-split-key: a fit on rows x outputs labels answers a split method's per-output form
/// (split_by_attribute) as one (n, k_j) view per output, k_j the core's counts; one output gives one part, the whole.
#[test]
fn a_split_method_answers_one_view_per_output() {
    report(cases::split_cases());
}
