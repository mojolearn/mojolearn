// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//
// THE LIGHT FORMS TEST of the Rust adapter (lane w18-stub, 2026-12-12): the crate linked against the STUB core library
// (src/capi/tests/stand_in/, the Mojo stand-in, built by tools/ops/adapter_forms.sh into a directory of its own and named by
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

use mojolearn::{call_function, ArrayData, ArrayMut, ArrayRef, ErrorKind, Estimator, FunctionArray, FunctionOutput,
                Outputs, ParamValue, Params, Value, WarningCategory};

fn call(path: &str, arrays: &[(&str, ArrayRef<'_>)], values: &[(&str, Value)]) -> Outputs {
    // audit w682d: the call by path takes each array as a FunctionArray (read here: the stub's paths write none)
    let arrays: Vec<(&str, FunctionArray<'_>)> = arrays.iter().map(|(k, a)| (*k, FunctionArray::Read(*a))).collect();
    call_function(path, &arrays, values).unwrap_or_else(|e| panic!("{path}: {e}"))
}

#[test]
fn a_shared_array_is_refused_where_the_function_writes_it() {
    // audit w682d: by path, a FunctionArray::Read (a shared slice) given for an array the function writes in place
    // (nn.init.constant_'s tensor, the manifest's "inplace") is refused before the library is reached, in words naming
    // the ArrayMut form; the same array lent as FunctionArray::Write reaches the library (the stub answers it)
    let data = [0.0f32; 4];
    let shared = ArrayRef::new(&data, &[2, 2]).unwrap();
    let e = call_function("nn.init.constant_", &[("tensor", FunctionArray::Read(shared))],
                          &[("val", Value::Float(1.0))]).unwrap_err();
    assert!(e.text().contains("tensor is written in place; give it as an ArrayMut"), "{}", e.text());
    let mut owned = [0.0f32; 4];
    let lent = ArrayMut::new(&mut owned, &[2, 2]).unwrap();
    let _ = call_function("nn.init.constant_", &[("tensor", FunctionArray::Write(lent))], &[("val", Value::Float(1.0))]);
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

/// The stub's record of the last sizing call (mojolearn_function_call_form), read through stub.form.
fn record_form() -> String {
    match call("stub.form", &[], &[]).get("call") {
        Some(FunctionOutput::Text(t)) => t.clone(),
        other => panic!("stub.form answered {other:?}"),
    }
}

/// The sizing call is given the block the call takes, its addresses included (lane w691, ABI 17), so each array's real
/// rank, shape and ELEMENT dtype reach it: the stand-in reads a described array's element dtype from its descriptor as
/// the core does (a described BOOL array's bare MOJOLEARN_LAYOUT_STRIDED word was read as float32; this runtime's copy
/// of the words is deleted).
#[test]
fn stub_forms_the_sizing_call_carries_each_arrays_dtype() {
    let b = [true, false, true, false, true, true];
    record(&[("a", ArrayRef::bools(&b, &[2, 3]).unwrap())], &[]);
    has(&line(&record_form(), "array a"), &["dtype=BOOL", "rank=2 shape=2x3"]);
    let f = [1.0f64, 2.0, 3.0, 4.0];
    record(&[("a", ArrayRef::new(&f, &[4]).unwrap())], &[]);
    has(&line(&record_form(), "array a"), &["dtype=F64", "rank=1 shape=4"]);
    let i = [1i32, 2];
    record(&[("a", ArrayRef::new(&i, &[2]).unwrap())], &[]);
    has(&line(&record_form(), "array a"), &["dtype=I32", "rank=1 shape=2"]);
}

/// An absent keyword against an empty one, a setting written 2 against 2.0, NaN and -0.0 bits, a dictionary of numeric
/// keys and one of number values.
#[test]
fn stub_forms_keywords() {
    use mojolearn::Dict;
    let empty: [f64; 0] = [];
    let rec = record(&[("a", ArrayRef::new(&empty, &[0]).unwrap())], &[]);
    has(&line(&rec, "array a"), &["rank=1 shape=0"]);
    assert!(!rec.contains("array b"), "an absent array was sent: {rec}");
    let rec = record(&[], &[("items", Value::Numbers(Vec::new())), ("nothing", Value::None)]);
    assert!(!line(&rec, "value items").contains("kind=NONE"), "an empty list was sent as None: {rec}");
    has(&line(&rec, "value nothing"), &["kind=NONE"]);
    let rec = record(&[], &[("i", Value::Int(2)), ("f", Value::Float(2.0))]);
    has(&line(&rec, "value i"), &["kind=INT", "integer=2"]);
    has(&line(&rec, "value f"), &["kind=FLOAT", "number=2 "]);
    // the header's one form of an integer outside int64: UNTYPED | INT with its decimal spelling, a BIGINT node inside a
    // nested value; the adapter computes, wraps or refuses nothing (was a TEXT value)
    let rec = record(&[], &[("big", Value::from(u64::MAX)), ("nested", Value::List(vec![Value::from(1u64 << 63)]))]);
    has(&line(&rec, "value big"), &["kind=INT", "flags=1024", "text=18446744073709551615"]);
    has(&line(&rec, "value nested"), &["B9223372036854775808"]);
    let rec = record(&[], &[("nan", Value::Float(f64::NAN)), ("payload", Value::Float(f64::from_bits(0x7ff8_0000_0000_0001))),
                            ("zero", Value::Float(-0.0))]);
    has(&line(&rec, "value nan"), &["bits=7ff8000000000000"]);
    has(&line(&rec, "value payload"), &["bits=7ff8000000000001"]);
    has(&line(&rec, "value zero"), &["bits=8000000000000000"]);
    let rec = record(&[], &[("numeric", Value::Dict(Dict::Numbers(vec![(1.0, 0.5), (2.0, 1.5)]))),
                            ("numbers", Value::Dict(Dict::Text(vec![("a".into(), 1.0), ("b".into(), 2.0)])))]);
    has(&line(&rec, "value numeric"), &["map=n:1=n:0.5;n:2=n:1.5;"]);
    let l = line(&rec, "value numbers");
    has(&l, &["map=t:a=n:1;t:b=n:2;"]);
    assert!(!l.split("map=").nth(1).unwrap_or("").contains("=t:"), "number values were sent as texts: {l}");
    // lane w712: a mask described as its bools; a dict whose values are numbers or texts as ONE TREE, a separator in a
    // key an ordinary character
    let mixed = Dict::Mixed(vec![("type".into(), mojolearn::DictValue::Text("linear".into())),
                                 ("b\u{1f}".into(), mojolearn::DictValue::Number(2.5))]);
    let rec = record(&[], &[("mask", Value::bools(&[true, false, true])), ("mixed", Value::Dict(mixed))]);
    has(&line(&rec, "value mask"), &["kind=INTEGERS", "dtype=BOOL", "shape=3", "sum=2"]);
    has(&line(&rec, "value mixed"), &["kind=TREE", "t:type=t:linear;", "=n:2.5;"]);
}

/// A fit's y [n] goes as a vector, [n, 1] as a matrix (MOJOLEARN_LAYOUT_Y_MATRIX).
#[test]
fn stub_forms_a_fits_y_vector_against_a_matrix() {
    use mojolearn::{MatrixView, Options};
    let mut est = Estimator::new("LinearRegression", &Params::new()).unwrap();
    let x = [1.0f64; 6];
    let y = [1.0f64, 2.0, 3.0];
    est.fit(MatrixView::new(&x, 3, 2).unwrap(), Some((&y[..]).into()), &Options::new()).unwrap();
    has(&line(&record_last(), "array y"), &["rank=1 shape=3"]);
    est.fit(MatrixView::new(&x, 3, 2).unwrap(), Some(MatrixView::new(&y, 3, 1).unwrap().into()), &Options::new())
        .unwrap();
    has(&line(&record_last(), "array y"), &["rank=2 shape=3x1"]);
    est.release().unwrap();
}

/// Keyed states (lane w712a: the canned group "attribute:fitters_"): two new models beside the names the core gives
/// their keys, 2 and 5.
#[test]
fn stub_forms_keyed_states() {
    use mojolearn::{MatrixView, Options};
    let mut est = Estimator::new("CauseSpecificCoxFitter", &Params::new()).unwrap();
    let (x, y) = ([1.0f64; 3], [1.0f64, 2.0, 3.0]);
    est.fit(MatrixView::new(&x, 3, 1).unwrap(), Some((&y[..]).into()), &Options::new()).unwrap();
    match est.present("fitters_").unwrap() {
        mojolearn::AttributeResult::NamedStates(models) => {
            let keys: Vec<&str> = models.iter().map(|(key, _)| key.as_str()).collect();
            assert_eq!(keys, ["2", "5"]);
            assert!(models.iter().all(|(_, model)| model.name() == "CoxPHFitter"));
        }
        _ => panic!("fitters_ is no map of states"),
    }
    est.release().unwrap();
}

/// A method output the core marks absent ("@present" 0: the stub's kneighbors under return_distance=false) is not in
/// the answer; the indices are read as before.
#[test]
fn stub_forms_a_method_output_marked_absent_is_left_out() {
    use mojolearn::{MatrixView, Options};
    let mut nn = Estimator::new("NearestNeighbors", &Params::new().with("n_neighbors", Value::Int(2))).unwrap();
    let x = [1.0f64; 3];
    nn.fit(MatrixView::new(&x, 3, 1).unwrap(), None, &Options::new()).unwrap();
    let q = [1.0f64; 2];
    let (both, _) = nn.call_member("kneighbors", Some(MatrixView::new(&q, 2, 1).unwrap().into()), None,
                                   &Options::new()).unwrap();
    assert_eq!(array(&both, "distances").data(), &ArrayData::F32(vec![0.5, 1.5, 2.5, 3.5]));
    let (only, _) = nn.call_member("kneighbors", Some(MatrixView::new(&q, 2, 1).unwrap().into()), None,
                                   &Options::new().keyword("return_distance", Value::Bool(false))).unwrap();
    has(&record_last(), &["value return_distance"]);
    assert!(only.get("distances").is_none(), "distances: {:?}", only.get("distances"));
    assert_eq!(array(&only, "indices").data(), &ArrayData::I64(vec![0, 1, 2, 3]));
    nn.release().unwrap();
}

/// A scalar attribute that may be Python's None is an `Option` (lane w698c): None, and one with its number.
#[test]
fn stub_forms_a_scalar_attribute_that_is_none() {
    use mojolearn::{MLPRegressor, MatrixView};
    let mut mlp = MLPRegressor::builder().build().unwrap();
    let (x, y) = ([1.0f64; 2], [1.0f64, 2.0]);
    mlp.fit(MatrixView::new(&x, 2, 1).unwrap(), &y[..]).unwrap();
    assert_eq!(mlp.best_loss_().unwrap(), None);
    assert_eq!(mlp.best_validation_score_().unwrap(), Some(0.75));
}

/// A model loaded from bytes and one loaded from a path reach the core as the same bytes.
#[test]
fn stub_forms_a_model_from_bytes_and_from_a_path() {
    let est = Estimator::new("KMeans", &Params::new().with("n_clusters", Value::Int(2))).unwrap();
    let data = est.save_bytes().unwrap();
    let from_bytes = Estimator::load_bytes("KMeans", &data, None).unwrap();
    let rec_bytes = record_last();
    let path = std::env::temp_dir().join(format!("mojolearn_stub_forms_{}.bin", std::process::id()));
    std::fs::write(&path, &data).unwrap();
    let from_path = Estimator::load_from("KMeans", &path, None).unwrap();
    let rec_path = record_last();
    let _ = std::fs::remove_file(&path);
    assert!(rec_bytes.starts_with("load ") && rec_bytes.contains("class=KMeans"), "{rec_bytes}");
    assert_eq!(rec_bytes, rec_path);
    for e in [est, from_bytes, from_path] {
        e.release().unwrap();
    }
}

fn counts() -> (f64, f64) {
    let out = call("stub.counts", &[], &[]);
    match (out.get("live"), out.get("double_frees")) {
        (Some(FunctionOutput::Scalar(l)), Some(FunctionOutput::Scalar(d))) => (*l, *d),
        other => panic!("stub.counts answered {other:?}"),
    }
}

/// Every state is freed exactly once (release, or drop); a released Estimator is moved, so no freed handle is ever sent
/// (the type system's), and the crate adopts no handle a caller names; threads call at once. (The handle above 2^53 a
/// function answers: runtime.rs `stub_forms_handles`, inside the crate where the generated handle form is.)
#[test]
fn stub_forms_handles_are_freed_once_and_threads_call_at_once() {
    // (the tests of this file run side by side, so the live count moves under this one: the double frees do not)
    let (_live, doubles) = counts();
    let a = Estimator::new("KMeans", &Params::new()).unwrap();
    a.release().unwrap();
    {
        let _dropped = Estimator::new("KMeans", &Params::new()).unwrap();
    }
    assert_eq!(counts().1, doubles, "a state was freed twice");
    let threads: Vec<_> = (0..16)
        .map(|k| {
            std::thread::spawn(move || {
                let rec = record(&[], &[("n", Value::Int(k))]);
                assert!(rec.contains(&format!("value n kind=INT integer={k}\n")), "thread {k}: {rec}");
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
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
    // lane w791: a sparse answer goes back in as it is (splu's L and U to splu_solve): one descriptor of its own parts
    let given = sparse.get("m").and_then(FunctionOutput::as_sparse).expect("a sparse answer's parts");
    assert_eq!((given.rows(), given.cols(), given.nnz()), (2, 3, 3));
    has(&line(&record(&[("a", ArrayRef::from(&given))], &[]), "array a"),
        &["layout=sparse", "format=csr", "rows=2", "cols=3", "nnz=3", "counts=3,3,3"]);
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
        let code = match word {
            "NotFittedError" => "NOT_FITTED",
            "MemoryError" => "OUT_OF_MEMORY",
            "AttributeError" | "NotImplementedError" => "UNSUPPORTED_OPERATION",
            "RuntimeError" => "INTERNAL",
            _ => "INVALID_ARGUMENT",
        };
        assert_eq!(e.code(), code, "{word}");
        assert!(e.field("reason").unwrap_or_default().starts_with("stub refusal of kind"), "{word}");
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

// lane w687 (L4; ABI 17): a CPU DLPack tensor (kDLCPU: the same entry the core serves for a CUDA / ROCm one), owned by
// a mojolearn::DlpackTensor, goes as a fit's X AS ITSELF (the direct form: the managed tensor's address,
// MOJOLEARN_LAYOUT_DLPACK); the stand-in describes it as the core does ("layout=dlpack", the values a host array would
// give), and the owner's Drop calls the producer's deleter exactly once, after the call.
#[repr(C)]
struct DlTensor {
    data: *mut std::ffi::c_void,
    device_type: i32,
    device_id: i32,
    ndim: i32,
    code: u8,
    bits: u8,
    lanes: u16,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}
#[repr(C)]
struct DlManaged {
    dl_tensor: DlTensor,
    manager_ctx: *mut std::ffi::c_void,
    deleter: Option<extern "C" fn(*mut DlManaged)>,
}
static DELETED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
extern "C" fn count_delete(_: *mut DlManaged) {
    DELETED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

#[test]
fn stub_forms_a_dlpack_tensor_goes_as_itself_and_is_freed_once() {
    use mojolearn::{DlpackTensor, Options, View};
    let mut x = [1.0f32, 2.0, 3.0, 4.0];
    let mut shape = [2i64, 2];
    let mut managed = DlManaged {
        dl_tensor: DlTensor { data: x.as_mut_ptr().cast(), device_type: 1, device_id: 0, ndim: 2, code: 2, bits: 32,
                              lanes: 1, shape: shape.as_mut_ptr(), strides: std::ptr::null_mut(), byte_offset: 0 },
        manager_ctx: std::ptr::null_mut(),
        deleter: Some(count_delete),
    };
    let before = DELETED.load(std::sync::atomic::Ordering::SeqCst);
    {
        // SAFETY: `managed` outlives the owner; its deleter only counts
        let owner = unsafe { DlpackTensor::from_raw(std::ptr::addr_of_mut!(managed).cast(), false) };
        let mut est = Estimator::new("StubWeights", &Params::new()).unwrap();
        est.fit_method("fit", Some(View::from(&owner)), None, &Options::new()).unwrap();
        has(&line(&record_last(), "array x"), &["layout=dlpack", "dtype=F32", "shape=2x2", "sum=10"]);
        assert_eq!(DELETED.load(std::sync::atomic::Ordering::SeqCst), before, "the core never calls the deleter");
        est.release().unwrap();
        // lane w701: the same tensor where a function writes in place, from a mutable borrow of its owner (as_array_mut);
        // a lent tensor, a read view of a shared borrow, goes read-only, by which the core refuses to write it (lane
        // w701a: the check is the core's)
        let mut owner = owner;
        let written = FunctionArray::Write(owner.as_array_mut());
        let _ = call_function("nn.init.constant_", &[("tensor", written)], &[("val", Value::Float(1.0))]);
        assert!(!line(&record(&[("a", owner.as_array())], &[]), "array a").contains("read_only=1"));
        let host = [0.0f32; 2];
        let lent = DlpackTensor::lend(&ArrayRef::new(&host, &[2]).unwrap(), false).unwrap();
        has(&line(&record(&[("a", lent.as_array())], &[]), "array a"), &["layout=dlpack", "read_only=1"]);
    }
    assert_eq!(DELETED.load(std::sync::atomic::Ordering::SeqCst), before + 1, "the owner frees it once");
    let _ = (&mut x, &mut shape);
}

/// The stub's record of the last estimator call (stub.last: a fit's X, y and sample_weight).
fn record_last() -> String {
    match call("stub.last", &[], &[]).get("call") {
        Some(FunctionOutput::Text(t)) => t.clone(),
        other => panic!("stub.last answered {other:?}"),
    }
}

/// Lane w705b: a frozen distribution's method makes exactly the call of its function form with the held arguments (the
/// same record, stub.last, which keeps a schema function's call too), so its answer is that call's, bit for bit: a
/// method of an own array, of none, of an optional array and of values.
#[test]
fn stub_forms_a_frozen_distribution_makes_its_function_forms_call() {
    use mojolearn::functions::stats::norm;
    let (x, loc, scale) = ([0.0f64, 1.0, 2.0], [1.0f64], [2.0f64]);
    let (lb, confidence) = ([0.0f64], [0.9f64]);
    let d = norm::frozen().loc(&loc[..]).scale(&scale[..]);
    let same = |name: &str, want: String| {
        assert!(want.starts_with(&format!("function stats.norm.{name}\n")), "{want}");
        assert_eq!(record_last(), want, "the frozen {name}'s call");
    };
    norm::cdf(&x[..]).loc(&loc[..]).scale(&scale[..]).call().unwrap();
    let want = record_last();
    d.cdf(&x[..]).call().unwrap();
    same("cdf", want);
    norm::mean().loc(&loc[..]).scale(&scale[..]).call().unwrap();
    let want = record_last();
    d.mean().call().unwrap();
    same("mean", want);
    norm::interval(&confidence[..]).loc(&loc[..]).scale(&scale[..]).call().unwrap();
    let want = record_last();
    d.interval(&confidence[..]).call().unwrap();
    same("interval", want);
    norm::expect().loc(&loc[..]).scale(&scale[..]).lb(&lb[..]).call().unwrap();
    let want = record_last();
    d.expect().lb(&lb[..]).call().unwrap();
    same("expect", want);
    norm::rvs().loc(&loc[..]).scale(&scale[..]).keyword("size", 3i64).keyword("random_state", 7i64).call().unwrap();
    let want = record_last();
    d.rvs().keyword("size", 3i64).keyword("random_state", 7i64).call().unwrap();
    same("rvs", want);
}

/// lane w779: an interpolator object makes its functions' calls with the data it holds; a value of the call that is also
/// held stands for the held one when it is given, None leaves it.
#[test]
fn stub_forms_an_interpolator_object_makes_its_functions_calls() {
    use mojolearn::functions::interpolate::{self, objects};
    let (x, y, at) = ([0.0f64, 1.0, 3.0], [0.0f64, 10.0, 30.0], [0.5f64, 2.0]);
    // (the body of Interp1d's one method, called by its path: the crate has no function for it)
    let _ = call("interpolate.interp1d_values",
                 &[("x", ArrayRef::from(&x[..])), ("y", ArrayRef::from(&y[..])), ("xnew", ArrayRef::from(&at[..]))],
                 &[("kind", Value::Text("nearest".into()))]);
    let want = record_last();
    assert!(want.starts_with("function interpolate.interp1d_values\n"), "{want}");
    let line = objects::Interp1d::builder(&x[..], &y[..]).with("kind", "nearest").build().unwrap();
    line.at(&at[..]).call().unwrap();
    assert_eq!(record_last(), want);
    assert!(objects::Interp1d::builder(&x[..], &y[..]).with("kinds", "nearest").build().is_err());
    assert!(line.at(&at[..]).with("nu", 1i64).call().is_err());
    let ends = [0.0f64, 1.0];
    let axes = || [ArrayRef::new(&ends, &[2]).unwrap(), ArrayRef::new(&ends, &[2]).unwrap()];
    let (v, point) = ([1.0f64, 2.0, 3.0, 4.0], [0.5f64, 0.5]);
    let (values, xi) = (ArrayRef::new(&v, &[2, 2]).unwrap(), ArrayRef::new(&point, &[1, 2]).unwrap());
    let grid = objects::RegularGridInterpolator::builder(axes(), values).with("method", "nearest").build().unwrap();
    for (given, method) in [(None, "nearest"), (Some(Value::Text("linear".into())), "linear"), (Some(Value::None), "nearest")] {
        interpolate::interpn(axes(), values, xi).keyword("method", method).call().unwrap();
        let want = record_last();
        let mut call = grid.at(xi);
        if let Some(word) = given {
            call = call.with("method", word);
        }
        call.call().unwrap();
        assert_eq!(record_last(), want, "method {method}");
    }
    // coordinate arrays, one per dimension: the key of the points once each, by the function and by the object
    let both = || objects::Coordinates(vec![ArrayRef::from(&x[..]), ArrayRef::from(&y[..])]);
    interpolate::interpn(axes(), values, both()).keyword("method", "nearest").call().unwrap();
    let want = record_last();
    assert_eq!(want.lines().filter(|l| l.starts_with("array xi ")).count(), 2, "{want}");
    grid.at(both()).call().unwrap();
    assert_eq!(record_last(), want);
}

/// lane w785: a method that changes what the object holds (set_yi) answers the changed object, which then makes the calls of
/// one made with the new values; the first one stays as it is.
#[test]
fn stub_forms_an_interpolator_object_is_changed_into_another() {
    use mojolearn::functions::interpolate::objects::BarycentricInterpolator;
    let (x, y, z, at) = ([0.0f64, 1.0, 3.0], [0.0f64, 10.0, 30.0], [5.0f64, 6.0, 8.0], [0.5f64, 2.0]);
    let first = BarycentricInterpolator::builder(&x[..], &y[..], None).build().unwrap();
    let fresh = BarycentricInterpolator::builder(&x[..], &z[..], None).build().unwrap();
    first.at(&at[..]).call().unwrap();
    let old = record_last();
    fresh.at(&at[..]).call().unwrap();
    let want = record_last();
    assert!(want != old && want.starts_with("function interpolate.barycentric_interpolate\n"), "{want}");
    let changed = first.set_yi(&z[..]).call().unwrap();
    let made = record_last();
    assert!(made.starts_with("function interpolate.barycentric_weights\n") && made.contains("\narray yi "), "{made}");
    changed.at(&at[..]).call().unwrap();
    assert_eq!(record_last(), want);
    first.at(&at[..]).call().unwrap();
    assert_eq!(record_last(), old);
}

/// lane w819: NonlinearConstraint's program goes as its handle, a side as one number or one a value (infinite ones too),
/// keep_feasible as given.
#[test]
fn stub_forms_a_nonlinear_constraint_is_sent_whole() {
    use mojolearn::{NonlinearConstraint, UserObjective};
    let fun = UserObjective::builder().set("program", "g.prog").build().unwrap();
    let rule = NonlinearConstraint::builder()
        .set("fun", &fun)
        .set("lb", 1.0f64)
        .set("ub", vec![2.0f64, f64::INFINITY])
        .set("keep_feasible", true)
        .build()
        .unwrap();
    let rec = record_last();
    has(&line(&rec, "value fun"), &["kind=ESTIMATOR"]);
    has(&line(&rec, "value lb"), &["kind=FLOAT"]);
    has(&line(&rec, "value ub"), &[" count=2"]);
    has(&line(&rec, "value keep_feasible"), &["kind=BOOL"]);
    drop(rule);
    drop(fun);
}

/// lane w1325: a control path is its coefficients where cdeint takes a path, and its knots and its interpolation go with
/// them; one of the two that the call gives itself stands.
#[test]
fn stub_forms_a_path_object_brings_its_knots_and_its_interpolation() {
    use mojolearn::functions::cde;
    let field = mojolearn::UserObjective::builder().set("program", "g.prog").build().unwrap();
    let (coeffs, z0, t, knots) = ([0.0f64, 1.0, 3.0], [1.0f64], [0.0f64, 2.0], [4.0f64, 5.0, 6.0, 7.0]);
    let path = cde::objects::LinearInterpolation::builder(&coeffs[..], None).build().unwrap();
    let part = |name: &str| path.held().array(name).unwrap().as_array_ref();
    cde::cdeint(part("X"), &z0[..], &t[..])
        .func(&field)
        .grid_points(part("grid_points"))
        .interpolation("linear")
        .call()
        .unwrap();
    let want = record_last();
    cde::cdeint(&path, &z0[..], &t[..]).func(&field).call().unwrap();
    let rec = record_last();
    assert!(rec.starts_with("function cde.cdeint\n"), "{rec}");
    has(&line(&rec, "value func"), &["kind=ESTIMATOR"]);
    for head in ["array X", "array grid_points", "value interpolation"] {
        assert_eq!(line(&rec, head), line(&want, head));
    }
    has(&line(&rec, "value interpolation"), &["text=linear"]);
    cde::cdeint(&path, &z0[..], &t[..]).func(&field).grid_points(&knots[..]).interpolation("cubic").call().unwrap();
    let rec = record_last();
    has(&line(&rec, "array grid_points"), &["sum=22"]);
    has(&line(&rec, "value interpolation"), &["text=cubic"]);
}

/// lane w813: a BFGS object is its strategy where a function takes an array; StateSpace's operators are its methods' calls,
/// with another system, an array on either side, and alone.
#[test]
fn stub_forms_an_object_is_its_array_and_has_its_operators() {
    use mojolearn::functions::{optimize, signal, spatial};
    let rule = optimize::objects::BFGS::builder().build().unwrap();
    optimize::rosen(rule.held().array("strategy").unwrap().as_array_ref()).call().unwrap();
    let want = record_last();
    assert!(want.starts_with("function optimize.rosen\n"), "{want}");
    optimize::rosen(&rule).call().unwrap();
    assert_eq!(record_last(), want);
    let (one, two) = ([1.0f64], [2.0f64]);
    // (lane w819: a k-d tree, which holds no fit, is the points it was made of)
    optimize::rosen(ArrayRef::new(&one, &[1, 1]).unwrap()).call().unwrap();
    let want = record_last();
    let tree = spatial::objects::KDTree::builder(ArrayRef::new(&one, &[1, 1]).unwrap()).build().unwrap();
    optimize::rosen(&tree).call().unwrap();
    assert_eq!(record_last(), want);
    let m = || Some(ArrayRef::new(&one, &[1, 1]).unwrap());
    let a = signal::objects::StateSpace::builder(m(), m(), m(), m(), None).build().unwrap();
    let b = signal::objects::StateSpace::builder(m(), m(), m(), m(), None).build().unwrap();
    let k = || ArrayRef::from(&two[..]);
    let joined = |name: &str| {
        let got = record_last();
        assert!(got.starts_with(&format!("function signal.system_{name}\n")) && got.contains("\narray other_A "), "{got}");
    };
    (&a * &b).unwrap();
    joined("series");
    (&a + &b).unwrap();
    joined("parallel");
    (&a - &b).unwrap();
    joined("difference");
    a.scaled(k()).call().unwrap();
    let want = record_last();
    (&a * k()).unwrap();
    assert!(record_last() == want && want.starts_with("function signal.system_scaled\n"), "{want}");
    a.offset_from(k()).call().unwrap();
    let want = record_last();
    (k() - &a).unwrap();
    assert!(record_last() == want && want.starts_with("function signal.system_offset_from\n"), "{want}");
    a.negated().call().unwrap();
    let want = record_last();
    (-&a).unwrap();
    assert!(record_last() == want && want.starts_with("function signal.system_negated\n"), "{want}");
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

/// A RandomStream given as random_state (core/seed_stream.mojo): the stream itself to the typed setter (a parameter
/// of several kinds, `impl Into<Value>`: `&rng`, `42`), sent as the stream's handle; `set` by name too.
#[test]
fn stub_forms_a_random_stream_is_given_as_a_seed() {
    use mojolearn::{KFold, RandomStream};
    let rng = RandomStream::builder().seed(42).build().unwrap();
    let folds = KFold::builder().n_splits(3).shuffle(true).random_state(&rng).build().unwrap();
    has(&line(&record_last(), "value random_state"), &["kind=ESTIMATOR"]);
    let fixed = KFold::builder().n_splits(3).shuffle(true).random_state(42).build().unwrap();
    has(&line(&record_last(), "value random_state"), &["kind=INT", "integer=42"]);
    let named = KFold::builder().n_splits(3).shuffle(true).set("random_state", &rng).build().unwrap();
    has(&line(&record_last(), "value random_state"), &["kind=ESTIMATOR"]);
    drop(named);
    drop(fixed);
    drop(folds);
    drop(rng);
}

/// The checks the adapter makes itself, before any call reaches the core: a view that does not hold its shape (a CSR
/// whose pointer or value count is wrong is the core's to refuse: handed over with its counts), a sequence batch's extents, a NUL byte in a name, a
/// tuple of texts packed with its unit separator, bytes that are no saved state; and a CSR X reaches the core by its
/// descriptor, never read as dense. (These were the adapter's own part of the hand tests over the real library,
/// tests/runtime.rs and tests/abi10.rs; what the core decides there is verify's and the C program's.)
#[test]
fn stub_forms_the_adapters_own_checks_before_any_call() {
    use mojolearn::{MatrixView, MatrixViewMut, Options, PackedText, SavedState, SparseMatrix, View};
    let data = [1.0f32; 5];
    assert_eq!(MatrixView::new(&data, 2, 3).expect_err("5 elements are not 2 x 3").kind(), &ErrorKind::ValueError);
    let mut out = [0.0f32; 5];
    assert!(MatrixViewMut::new(&mut out, 2, 3).is_err());
    let (indptr, indices, values) = ([0i64, 1, 2, 3], [0i32, 1, 2], [1.0f64, 2.0, 3.0]);
    // lengths that disagree with the shape go over as they are, with their counts: the core refuses them
    // (src/core/sparse_counts.mojo), the adapter decides nothing
    let short = SparseMatrix::csr(3, 3, &indptr[..3], &indices, Some(&values[..2])).expect("handed over as given");
    let mut est = Estimator::new("KMeans", &Params::new()).unwrap();
    est.fit(View::from(&short), None, &Options::new()).unwrap();
    has(&line(&record_last(), "array X"), &["layout=sparse", "rows=3", "nnz=3", "counts=3,3,2"]);
    est.release().unwrap();
    let sp = SparseMatrix::csr(3, 3, &indptr, &indices, Some(&values[..])).unwrap().canonical();
    assert_eq!((sp.rows(), sp.cols(), sp.nnz()), (3, 3, 3));
    let seq = [0.5f32; 24];
    let v = View::sequences(&seq, 2, 3, 4).unwrap();
    assert_eq!((v.rows(), v.cols()), (2, 12));
    assert!(View::sequences(&seq, 2, 3, 5).is_err(), "24 elements are not 2 x 3 x 5");
    assert!(View::sequences(&seq, 24, 0, 1).is_err(), "a batch has at least one step");
    let e = Estimator::new("K\0Means", &Params::new()).expect_err("a NUL byte in a name");
    assert_eq!(e.kind(), &ErrorKind::ValueError);
    // (a text value holding NUL is no longer the adapter's to refuse: it travels as a TREE of TEXT leaves with their
    // lengths, as Python sends it, and the core takes it or refuses it; runtime.rs a_text_or_texts_holding_nul_travel_as_a_tree)
    // (lane w712: a label holding NUL is the core's to refuse: sent with the byte count that shows it, a clone with its
    // own buffer)
    let texts = PackedText::new(&["a", "b\0c"]).unwrap().clone();
    has(&line(&record(&[("a", (&texts).into())], &[]), "array a"), &["dtype=TEXT", "shape=2", "bytes=6"]);
    // the text labels of several outputs: one buffer, row by row, with its extents
    let several = PackedText::matrix(&["a", "x", "b", "yy", "a", "x"], 3, 2).unwrap().clone();
    assert_eq!((several.len(), several.outputs()), (6, 2));
    has(&line(&record(&[("a", (&several).into())], &[]), "array a"), &["dtype=TEXT", "rank=2 shape=3x2", "texts=a|x|b|yy|a|x"]);
    assert!(PackedText::matrix(&["a", "x", "b"], 2, 2).is_err(), "3 texts are not 2 x 2");
    let mut knn = Estimator::new("KNeighborsClassifier", &Params::new()).unwrap();
    let points = [1.0f32; 6];
    knn.fit(MatrixView::new(&points, 3, 2).unwrap(), Some((&several).into()), &Options::new()).unwrap();
    has(&line(&record_last(), "array y"), &["dtype=TEXT", "rank=2 shape=3x2"]);
    knn.release().unwrap();
    // (lane w712: a list of models' names described with their byte count, so one may hold the unit separator)
    let steps = Value::named_estimators(&[("a\u{1f}b", Nested::Drop), ("c", Nested::Drop)]);
    has(&line(&record(&[], &[("steps", steps)]), "value steps"), &["kind=ESTIMATOR_LIST", "count=2 bytes=6"]);
    assert_eq!(
        Value::tuple_texts(&[&["w", "1"][..], &["b", "2"][..]]),
        Value::List(vec![
            Value::Tuple(vec![Value::Text("w".to_owned()), Value::Text("1".to_owned())]),
            Value::Tuple(vec![Value::Text("b".to_owned()), Value::Text("2".to_owned())]),
        ])
    );
    assert!(SavedState::from_bytes(b"short").is_err(), "a foreign buffer is no saved state");
    let mut est = Estimator::new("KMeans", &Params::new()).unwrap();
    est.fit(View::from(&sp), None, &Options::new()).unwrap();
    has(&line(&record_last(), "array X"), &["layout=sparse", "format=csr", "rows=3", "cols=3", "nnz=3"]);
    est.release().unwrap();
}

/// An orbit's mu: a number by the name callers write (its setter, or a named value of the call by path) is an array of rank 0
/// under that name; an array given by `mu_array` is itself; unset, it is not sent.
#[test]
fn stub_forms_a_number_is_the_array_it_stands_for() {
    let (r, v, each) = ([1.0f64, 2.0, 3.0], [4.0f64, 5.0, 6.0], [7.0f64, 8.0]);
    let (at, speed) = (ArrayRef::new(&r, &[3]).unwrap(), ArrayRef::new(&v, &[3]).unwrap());
    let kepler = || mojolearn::functions::astro::state_to_kepler(at, speed).deg(true);
    kepler().call().unwrap();
    let rec = record_last();
    assert!(rec.starts_with("function astro.state_to_kepler\n") && !rec.contains("mu"), "{rec}");
    has(&line(&rec, "value deg"), &["kind=BOOL"]);
    kepler().mu(2.5).call().unwrap();
    let rec = record_last();
    has(&line(&rec, "array mu"), &["rank=0", "sum=2.5"]);
    assert!(!rec.contains("value mu"), "{rec}");
    kepler().mu_array(ArrayRef::new(&each, &[2]).unwrap()).call().unwrap();
    has(&line(&record_last(), "array mu"), &["rank=1 shape=2", "sum=15"]);
    call("astro.state_to_kepler", &[("r", at), ("v", speed)], &[("mu", Value::Int(3))]);
    has(&line(&record_last(), "array mu"), &["rank=0", "sum=3"]);
}

/// THE FORMS THIS TEST CANNOT EXPRESS, counted and named (each printed on every run): the crate has no safe public way
/// to name a raw handle (an `Estimator` owns the state it made or adopted; only `unsafe` constructors, whose contract
/// excludes a handle the library never made, take one), so "an unknown handle is refused" is not a Rust case.
const OMITTED: &[&str] = &["an unknown or freed handle refused: no safe public entry names a raw handle"];

#[test]
fn stub_forms_omitted_cases_are_counted() {
    for o in OMITTED {
        println!("OMITTED {o}");
    }
    assert_eq!(OMITTED.len(), 1, "a new omission is named here and counted");
}

/// Lane w481: a CSR X's `transform_sparse` and `fit_transform_sparse` are each ONE call with no dst and a RESULT
/// ("out dst=0 result=1" in the stand-in's record), op TRANSFORM and op FIT, answered in CSR form from the RESULT's
/// parts (the stand-in's canned group "sparse_same"). The fit form had no sparse companion: `fit_transform` sized a
/// dense dst, which the core refuses for a sparse X.
#[test]
fn stub_forms_transform_and_fit_transform_of_a_csr_x() {
    use mojolearn::{Log1pTransformer, SparseMatrix};
    let (indptr, indices, values) = ([0i64, 2, 3], [0i64, 2, 1], [1.0f64, 2.0, 3.0]);
    let x = SparseMatrix::csr(2, 3, &indptr, &indices, Some(&values[..])).unwrap();
    let mut m = Log1pTransformer::builder().build().unwrap();
    let fitted = m.fit_transform_sparse(&x, None).unwrap();
    let check = |what: &str, op: i64, got: &mojolearn::SparseOutput| {
        let rec = record_last();
        assert!(rec.starts_with(&format!("member op={op}\n")), "{what}: {rec}");
        assert_eq!(line(&rec, "out"), "out dst=0 result=1", "{what}: {rec}");
        assert_eq!((got.rows, got.cols), (2, 3), "{what}");
        assert_eq!(got.data, vec![0.5, 1.5, 2.5], "{what}");
        assert_eq!(got.indptr.as_deref(), Some(&[0i64, 2, 3][..]), "{what}");
        assert_eq!(got.indices.as_deref(), Some(&[0i64, 2, 1][..]), "{what}");
    };
    check("fit_transform_sparse", 3, &fitted);
    let out = m.transform_sparse(&x, None).unwrap();
    check("transform_sparse", 9, &out);
}
