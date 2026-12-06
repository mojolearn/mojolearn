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

use cases::{Case, CaseValue, Fixture, CASES, FIXTURES, FUNCTION_CASES, REFUSED_BY_NAME, SCHEMA_HASH};
use mojolearn::{
    call_function, column, Attribute, Device, Error, Estimator, Labels, MatrixView, Mode, Options, Output, Params,
    Target, Value,
};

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
        CaseValue::Str(s) => Value::Text(s.to_owned()),
        CaseValue::None => Value::None,
        CaseValue::Numbers(n) => Value::Numbers(n.to_vec()),
        CaseValue::Array { data, cols } => Value::Array { data: data.to_vec(), cols },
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
    let fx = fixture(case);
    let mut est = Estimator::new(case.estimator, p)?;
    let y = y_of(&est, fx)?;
    est.fit(x_of(fx), y, &Options::new())?;
    Ok(est)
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
/// e.g. 4 on a laptop), each worker taking the next case; the crate's process lock serializes the calls of families
/// that are not free-threaded (and, for now, construction and the schema reads). Returns every failure.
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
        } else {
            fit_case(case, &p).map(|_| ())
        };
        expect_refused(failures, &what, got, r.text);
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
    }
}

#[test]
fn the_abi_6_cases_unknown_fit_keyword_numeric_labels_target_axis() {
    // test-conformance.R:67-114
    report(each_case(|case, failures| {
        let est = case.estimator;
        let fx = fixture(case);
        let x = x_of(fx);
        let got = Estimator::new(est, &params(case, None)).and_then(|mut model| {
            let y = y_of(&model, fx)?;
            model.fit(x, y, &Options::new().keyword("bogus", true))
        });
        expect_refused(failures, &format!("{est} fit(bogus=True)"), got, case.unknown_keyword);
        if case.labels {
            if let Err(e) = labels_case(case, fx) {
                failures.push(format!("{est}: numeric labels: {e}"));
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
        if case.digest {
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
            expect_refused(failures, &format!("{est} {}={other}", d.param), got, text);
        }
        if let Some(md) = &case.mode {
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

#[test]
fn every_served_function_without_required_arrays_refuses_an_unknown_keyword() {
    // capi/tests/function_conformance.json: the unknown keyword in the function's words. A function with required
    // arrays is not replayed here: the generic case carries no fixture arrays (its family's C smoke covers it).
    report(each(FUNCTION_CASES, |f, failures| {
        if f.skip.is_none() && f.required_arrays == 0 {
            let got = call_function(f.path, &[], &[("bogus", Value::Bool(true))]).map(|_| ());
            expect_refused(failures, f.path, got, f.unknown_keyword);
        }
    }));
}
