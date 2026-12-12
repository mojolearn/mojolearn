// SPDX-License-Identifier: Apache-2.0
//
// THE LIGHT FORMS TEST of the Rust adapter (lane w18-stub, 2026-12-12): the crate linked against the STUB core library
// (src/capi/tests/stub/mojolearn_stub.c, built by tools/ops/adapter_forms.sh into a directory of its own and named by
// MOJOLEARN_LIB_DIR, as build.rs reads it for the real library). No estimator math, no fixture: what the adapter SENDS
// is checked in the stub's record of the call (stub.echo's TEXT output, read through the crate's own function path),
// what it READS in the canned answers of the stub's functions. Compiled only with the cfg the light tier passes, so the
// crate's own gate (cargo test, clippy --all-targets) sees an empty file:
//
//     RUSTFLAGS="--cfg mojolearn_stub_forms" cargo test --test stub_forms
//
// What it cannot catch: anything the core computes or decides (that stays with the conformance cases).
#![allow(unexpected_cfgs)]
#![cfg(mojolearn_stub_forms)]

use mojolearn::{call_function, ArrayData, ArrayRef, ErrorKind, Estimator, FunctionOutput, Outputs, ParamValue, Params,
                Value, WarningCategory};

fn call(path: &str, arrays: &[(&str, ArrayRef<'_>)], values: &[(&str, Value)]) -> Outputs {
    call_function(path, arrays, values).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn record(arrays: &[(&str, ArrayRef<'_>)], values: &[(&str, Value)]) -> String {
    match call("stub.echo", arrays, values).get("call") {
        Some(FunctionOutput::Text(t)) => t.clone(),
        other => panic!("stub.echo answered {other:?}"),
    }
}

fn line(record: &str, head: &str) -> String {
    record
        .lines()
        .find(|l| l.starts_with(&format!("{head} ")))
        .unwrap_or_else(|| panic!("no line {head:?} in the record:\n{record}"))
        .to_owned()
}

fn has(line: &str, parts: &[&str]) {
    for p in parts {
        assert!(line.contains(p), "{line:?} lacks {p:?}");
    }
}

#[test]
fn stub_forms_the_library_is_the_stub() {
    assert_eq!(mojolearn::core_version().unwrap(), "0.0.0+stub");
}

#[test]
fn stub_forms_arrays_sent() {
    let m = [1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    has(&line(&record(&[("a", ArrayRef::new(&m, &[2, 3]).unwrap())], &[]), "array a"),
        &["dtype=F64", "rank=2 shape=2x3", "sum=21", "row0=1,2,3"]);
    let f = [1.5f32, 2.0];
    has(&line(&record(&[("a", ArrayRef::new(&f, &[2]).unwrap())], &[]), "array a"), &["dtype=F32 ", "sum=3.5"]);
    let i = [1i32, 0, 1];
    has(&line(&record(&[("a", ArrayRef::new(&i, &[3]).unwrap())], &[]), "array a"), &["dtype=I32 ", "sum=2"]);
    let l = [1i64, 0, 1];
    has(&line(&record(&[("a", ArrayRef::new(&l, &[3]).unwrap())], &[]), "array a"), &["dtype=I64 ", "sum=2"]);
    let u = [1u8, 0, 1];
    has(&line(&record(&[("a", ArrayRef::of(&u, &[3]).unwrap())], &[]), "array a"), &["dtype=U8 ", "sum=2"]);
    let b = [true, false, true];
    has(&line(&record(&[("a", ArrayRef::bools(&b, &[3]).unwrap())], &[]), "array a"), &["dtype=BOOL ", "sum=2"]);
    let cube: Vec<f64> = (0..8).map(f64::from).collect();
    has(&line(&record(&[("a", ArrayRef::new(&cube, &[2, 2, 2]).unwrap())], &[]), "array a"),
        &["rank=3 shape=2x2x2", "sum=28"]);
    let scalar = [2.5f64];
    has(&line(&record(&[("a", ArrayRef::new(&scalar, &[]).unwrap())], &[]), "array a"), &["rank=0", "sum=2.5"]);
}

#[test]
fn stub_forms_values_sent() {
    let rec = record(&[], &[("alpha", Value::Float(0.5)), ("n", Value::Int(3)), ("name", Value::Text("hi".into())),
                            ("flag", Value::Bool(true)), ("nothing", Value::None), ("pair", Value::Numbers(vec![1.0, 2.0]))]);
    has(&line(&rec, "value alpha"), &["kind=FLOAT", "number=0.5"]);
    has(&line(&rec, "value n"), &["kind=INT", "integer=3"]);
    has(&line(&rec, "value name"), &["kind=TEXT", "text=hi"]);
    has(&line(&rec, "value flag"), &["kind=BOOL", "number=1"]);
    has(&line(&rec, "value nothing"), &["kind=NONE"]);
    has(&line(&rec, "value pair"), &["sum=3"]);
}

fn array<'a>(out: &'a Outputs, name: &str) -> &'a mojolearn::NdArray {
    match out.get(name) {
        Some(FunctionOutput::Array(a)) => a,
        other => panic!("{name}: {other:?}"),
    }
}

#[test]
fn stub_forms_every_dtype_read() {
    let out = call("stub.dtypes", &[], &[]);
    assert_eq!(array(&out, "f32").data(), &ArrayData::F32(vec![1.5, -2.0]));
    assert_eq!(array(&out, "f64").data(), &ArrayData::F64(vec![1.5, -2.0]));
    assert_eq!(array(&out, "i32").data(), &ArrayData::I32(vec![7, -3]));
    assert_eq!(array(&out, "i64").data(), &ArrayData::I64(vec![1 << 40, -3]));
    assert_eq!(array(&out, "u8").data(), &ArrayData::U8(vec![0, 255]));
    assert_eq!(array(&out, "c64").complex64(), Some(vec![[1.0, 2.0], [3.0, -4.0]]));
    assert_eq!(array(&out, "c128").complex128(), Some(vec![[1.0, 2.0], [3.0, -4.0]]));
    assert_eq!(array(&out, "u32").u32s(), Some(vec![0, 4294967295]));
    assert_eq!(array(&out, "i8").i8s(), Some(vec![-128, 127]));
    assert_eq!(array(&out, "i16").i16s(), Some(vec![-32768, 32767]));
    assert_eq!(array(&out, "u16").u16s(), Some(vec![0, 65535]));
    assert_eq!(array(&out, "u64").u64s(), Some(vec![0, u64::MAX]));
    let dt = array(&out, "datetime");
    assert_eq!((dt.data(), dt.unit()), (&ArrayData::I64(vec![0, 86400]), 7 | (1 << 8)));
    let td = array(&out, "timedelta");
    assert_eq!((td.data(), td.unit()), (&ArrayData::I64(vec![10, -5]), 8 | (10 << 8)));
    for name in ["f16", "bf16", "bool"] {
        assert!(matches!(out.get(name), Some(FunctionOutput::Array(_))), "{name}: {:?}", out.get(name));
    }
    assert_eq!(out.get("text"), Some(&FunctionOutput::Texts(vec!["a".into(), "bc".into(), "".into()])));
    assert!(matches!(out.get("none"), None | Some(FunctionOutput::None)), "none: {:?}", out.get("none"));
}

#[test]
fn stub_forms_ranks_dst_scalar_absent_zero_width() {
    let out = call("stub.ranks", &[], &[]);
    assert_eq!(out.get("r0"), Some(&FunctionOutput::Scalar(1.5)));
    assert_eq!(array(&out, "r1").data(), &ArrayData::F64(vec![1.0, 2.0, 3.0]));
    let r2 = array(&out, "r2");
    assert_eq!(r2.shape(), &[2, 3]);
    assert_eq!(r2.data(), &ArrayData::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    assert_eq!(array(&out, "r3").shape(), &[2, 2, 2]);
    assert!(matches!(out.get("absent"), None | Some(FunctionOutput::None)), "absent: {:?}", out.get("absent"));
    assert_eq!(array(&out, "zw").shape(), &[2, 0]);
}

#[test]
fn stub_forms_nested_sparse_bytes_labels() {
    let nested = call("stub.nested", &[], &[]);
    match nested.get("a") {
        Some(FunctionOutput::Tuple(items)) => {
            assert_eq!(items.len(), 2);
            assert_eq!(items[1], FunctionOutput::Text("x".into()));
        }
        other => panic!("a: {other:?}"),
    }
    assert!(matches!(nested.get("b"), Some(FunctionOutput::Map(_))), "b: {:?}", nested.get("b"));
    let sparse = call("stub.sparse", &[], &[]);
    assert!(matches!(sparse.get("m"), Some(FunctionOutput::Map(_)) | Some(FunctionOutput::Sparse(_))),
            "m: {:?}", sparse.get("m"));
    match call("stub.bytes", &[], &[]).get("items") {
        Some(FunctionOutput::List(items)) => {
            assert_eq!(items.len(), 2);
            match (&items[0], &items[1]) {
                (FunctionOutput::Array(a), FunctionOutput::Array(b)) => {
                    assert_eq!(a.data(), &ArrayData::U8(b"a\0b".to_vec()));
                    assert_eq!(b.data(), &ArrayData::U8(Vec::new()));
                }
                other => panic!("items: {other:?}"),
            }
        }
        other => panic!("items: {other:?}"),
    }
    let labels = call("stub.labels", &[], &[]);
    for name in ["fixed", "objects"] {
        assert_eq!(labels.get(name), Some(&FunctionOutput::Texts(vec!["cat".into(), "dog".into()])), "{name}");
    }
}

#[test]
fn stub_forms_warnings_and_error_words() {
    let out = call("stub.warn", &[], &[]);
    let w = out.warnings();
    assert_eq!(w.len(), 2);
    assert_eq!(w[0].category(), WarningCategory::User);
    assert_eq!(w[0].text(), "stub warning one");
    assert_eq!(w[1].category(), WarningCategory::Runtime);
    for (word, kind) in [("ValueError", ErrorKind::ValueError), ("TypeError", ErrorKind::TypeError),
                         ("KeyError", ErrorKind::KeyError), ("IndexError", ErrorKind::IndexError),
                         ("AttributeError", ErrorKind::AttributeError),
                         ("NotImplementedError", ErrorKind::NotImplementedError),
                         ("RuntimeError", ErrorKind::RuntimeError), ("NotFittedError", ErrorKind::NotFittedError),
                         ("MemoryError", ErrorKind::Other("MemoryError".into()))] {
        let e = call_function("stub.refuse", &[], &[("kind", Value::Text(word.into()))]).unwrap_err();
        assert_eq!(e.kind(), &kind, "{word}");
        assert!(e.text().contains(&format!("stub refusal of kind {word}")), "{}", e.text());
    }
    let e = call_function("stub.refuse", &[], &[("kind", Value::Text(String::new())), ("field", Value::Bool(true))])
        .unwrap_err();
    assert_eq!(e.field("stub_field"), Some("forty-two"));
}

/// lane w39-owners: a MATRIX sample_weight (a sequence estimator's one weight a step) goes DESCRIBED, a rank-2
/// strided array with its shape, so the core reads the shape (and refuses it for a per-row estimator naming it); was
/// rows * cols elements of a plain vector. A vector of weights stays a plain vector.
#[test]
fn stub_forms_a_matrix_sample_weight_keeps_its_shape() {
    use mojolearn::{MatrixView, Options};
    let mut est = Estimator::new("StubWeights", &Params::new()).unwrap();
    let w = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    est.fit_method("fit", None, None, &Options::new().sample_weight(MatrixView::new(&w, 2, 3).unwrap())).unwrap();
    let rec = record_last();
    has(&line(&rec, "array sample_weight"), &["dtype=F32 layout=strided", "rank=2 shape=2x3", "strides=12,4", "sum=21",
                                               "row0=1,2,3"]);
    let v = [0.5f64, 1.5];
    est.fit_method("fit", None, None, &Options::new().sample_weight(&v[..])).unwrap();
    has(&line(&record_last(), "array sample_weight"), &["dtype=F64 layout=C", "rank=1 shape=2", "sum=2"]);
    est.release().unwrap();
}

/// The stub's record of the last estimator call (stub.last: a fit's X, y and sample_weight).
fn record_last() -> String {
    match call("stub.last", &[], &[]).get("call") {
        Some(FunctionOutput::Text(t)) => t.clone(),
        other => panic!("stub.last answered {other:?}"),
    }
}

#[test]
fn stub_forms_a_refused_set_params_leaves_the_state() {
    let mut est = Estimator::new("KMeans", &Params::new().with("n_clusters", Value::Int(3))).unwrap();
    assert!(est.set_params(&Params::new().with("n_clusters", Value::Text("refuse".into()))).is_err());
    assert_eq!(est.get_param("n_clusters").unwrap(), ParamValue::Int(3));
    est.set_params(&Params::new().with("n_clusters", Value::Int(5))).unwrap();
    assert_eq!(est.get_param("n_clusters").unwrap(), ParamValue::Int(5));
    est.release().unwrap();
}
