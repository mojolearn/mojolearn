// SPDX-License-Identifier: Apache-2.0
//! Hand tests of the runtime (src/runtime.rs) through the generated API: handle release, a freed handle refused in
//! words, the core's error text and class word, a view read where it lies vs the core's one cast, the caller's own
//! output buffer, an in-place transform, integer labels, float64 weights, and a nested estimator value (the manifest
//! has no parameter that takes an estimator yet, so the nested value is checked only as refused where it is not
//! taken). Expectations are
//! the R package's for the same calls (file:line given) or properties (two runs agree, two layouts agree); no number
//! is computed here as a reference.

use mojolearn::{
    column, Attribute, ErrorKind, Estimator, KMeans, Labels, MatrixView, MatrixViewMut, Mode, Nested, Options, Output,
    PackedText, ParamValue, Params, RandomForestClassifier, RandomForestRegressor, SavedState, StandardScaler, Target,
    Value,
};

type TestResult = Result<(), mojolearn::Error>;

/// The R smoke fixture (r/mojolearn/tests/testthat/helper-data.R:16-23): two groups of six rows, around 0 and 10.
fn smoke_x() -> Vec<f64> {
    let (group, d) = (6usize, 3usize);
    let mut x = vec![0.0; 2 * group * d];
    for g in 0..2 {
        for i in 0..group {
            for j in 0..d {
                x[(g * group + i) * d + j] = g as f64 * 10.0 + (((i + j) % 3) as f64 - 1.0) * 0.25;
            }
        }
    }
    x
}

fn as_f32(x: &[f64]) -> Vec<f32> {
    x.iter().map(|&v| v as f32).collect()
}

/// The same matrix in column-major order (the test's own data, laid out as R or Julia hold it).
fn column_major(x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[i + j * rows] = x[i * cols + j];
        }
    }
    out
}

#[test]
fn typed_fit_predict_attribute() -> TestResult {
    let x = smoke_x();
    let view = MatrixView::new(&x, 12, 3)?;
    let mut km = KMeans::builder().n_clusters(2).random_state(7).build()?;
    km.fit(view)?;
    let labels = km.predict(view)?;
    assert_eq!((labels.rows(), labels.cols()), (12, 1));
    let l = labels.as_slice();
    // two groups ten apart: each group is one cluster, numbered from 0
    assert!(l.iter().all(|&c| c == 0 || c == 1));
    assert!(l[..6].iter().all(|&c| c == l[0]) && l[6..].iter().all(|&c| c == l[6]) && l[0] != l[6]);
    let centers = km.cluster_centers_()?;
    assert_eq!((centers.rows(), centers.cols()), (2, 3));
    assert_eq!(km.n_features_in_()?, 3);
    Ok(())
}

#[test]
fn the_digest_is_a_function_of_the_fit() -> TestResult {
    let x = smoke_x();
    let view = MatrixView::new(&x, 12, 3)?;
    let fit = || -> Result<KMeans, mojolearn::Error> {
        let mut km = KMeans::builder().n_clusters(2).random_state(7).build()?;
        km.fit(view)?;
        Ok(km)
    };
    let (a, b) = (fit()?.digest(), fit()?.digest());
    if column()?.mode == Mode::Fast {
        // fast promises no identical bits: digest_'s words (test-conformance.R:155-158)
        let e = a.expect_err("a fast library's model has no digest");
        assert!(e.text().contains("digest_ exists in identical mode only"), "{e}");
    } else {
        let (a, b) = (a?, b?);
        assert_eq!(a.len(), 64);
        assert!(a.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)));
        assert_eq!(a, b);
    }
    Ok(())
}

#[test]
fn a_refusal_is_the_cores_text_and_class_word() {
    // test-conformance.R:62-63: the core refuses a misspelled name in Python's words
    let e = Estimator::new("StandardScaler", &Params::new().with("with_maen", false))
        .expect_err("an unknown keyword is refused");
    assert_eq!(e.kind(), &ErrorKind::TypeError);
    assert!(e.text().starts_with("TypeError: StandardScaler.__init__() got an unexpected keyword argument 'with_maen'"));
    assert_eq!(e.to_string(), e.text());
    assert!(e.message().starts_with("StandardScaler.__init__()"));
    // an estimator name the schema does not know: an error, never a panic
    assert!(Estimator::new("NoSuchEstimator", &Params::new()).is_err());
    // a name with a NUL byte cannot be a C string: refused here in the same form
    let e = Estimator::new("K\0Means", &Params::new()).expect_err("a NUL byte is refused");
    assert_eq!(e.kind(), &ErrorKind::ValueError);
}

#[test]
fn a_view_that_does_not_hold_its_shape_is_refused() {
    let data = [1.0f32; 5];
    let e = MatrixView::new(&data, 2, 3).expect_err("5 elements are not 2 x 3");
    assert_eq!(e.kind(), &ErrorKind::ValueError);
    let mut out = [0.0f32; 5];
    assert!(MatrixViewMut::new(&mut out, 2, 3).is_err());
}

#[test]
fn release_is_once_and_a_freed_handle_is_refused_in_words() -> TestResult {
    let x = smoke_x();
    let view = MatrixView::new(&x, 12, 3)?;
    // drop frees the state once
    {
        let mut km = KMeans::builder().n_clusters(2).build()?;
        km.fit(view)?;
    }
    // close frees it now and reports the status; the value is gone, so it cannot be freed twice
    let km = KMeans::builder().n_clusters(2).build()?;
    let handle = km.as_estimator().state_ref();
    km.close()?;
    // the freed handle given as a value: refused in words, never a crash. KMeans' n_clusters takes no estimator
    // (core/member_schema.mojo:824), so this shows a stale handle is harmless, not which check refuses it: the
    // manifest has no parameter that takes an estimator yet (a test of the state table's freed-handle refusal is owed
    // when one is served)
    let got = KMeans::builder()
        .set("n_clusters", Value::Estimator(Nested::State(handle)))
        .build()
        .and_then(|mut m| m.fit(view));
    assert!(got.is_err());
    Ok(())
}

#[test]
fn a_nested_estimator_where_the_parameter_takes_none_is_refused() -> TestResult {
    // core/member_schema.mojo:824: "TypeError: {estimator}: <p>={repr} is an estimator, which <p> does not take"
    let x = smoke_x();
    let view = MatrixView::new(&x, 12, 3)?;
    let other = StandardScaler::builder().build()?;
    let got = KMeans::builder().set("n_clusters", &other).build().and_then(|mut m| m.fit(view));
    let e = got.expect_err("n_clusters takes no estimator");
    assert_eq!(e.kind(), &ErrorKind::TypeError, "{e}");
    Ok(())
}

#[test]
fn a_view_is_read_where_it_lies_and_another_layout_is_cast_once_by_the_core() -> TestResult {
    // float32 row-major: read as it is; float64 column-major: cast once by the core. Same matrix, same predictions.
    let x = smoke_x();
    let x32 = as_f32(&x);
    let xc = column_major(&x, 12, 3);
    let row_major = MatrixView::new(&x32, 12, 3)?;
    let col_major = MatrixView::column_major(&xc, 12, 3)?;
    let mut km = KMeans::builder().n_clusters(2).random_state(7).build()?;
    km.fit(row_major)?;
    assert_eq!(km.predict(row_major)?, km.predict(col_major)?);
    let mut kc = KMeans::builder().n_clusters(2).random_state(7).build()?;
    kc.fit(col_major)?;
    assert_eq!(km.cluster_centers_()?, kc.cluster_centers_()?);
    Ok(())
}

#[test]
fn an_output_into_the_callers_buffer_and_in_place() -> TestResult {
    let x32 = as_f32(&smoke_x());
    let view = MatrixView::new(&x32, 12, 3)?;
    let mut scaler = StandardScaler::builder().copy(false).build()?;
    scaler.fit(view)?;
    let owned = scaler.transform(view)?;
    // into the caller's buffer: no allocation, the same values
    let mut buf = vec![0.0f32; 36];
    scaler.transform_into(view, MatrixViewMut::new(&mut buf, 12, 3)?)?;
    assert_eq!(owned.as_slice(), buf.as_slice());
    // a buffer of the wrong shape is refused before the call
    let mut short = vec![0.0f32; 33];
    let e = scaler.transform_into(view, MatrixViewMut::new(&mut short, 11, 3)?).expect_err("11 rows are not 12");
    assert_eq!(e.kind(), &ErrorKind::ValueError);
    // in place (copy=False): the caller's X is the output
    let mut inplace = x32.clone();
    scaler.as_estimator().call_in_place("transform", MatrixViewMut::new(&mut inplace, 12, 3)?, &Options::new())?;
    assert_eq!(owned.as_slice(), inplace.as_slice());
    Ok(())
}

#[test]
fn integer_labels_and_float64_weights() -> TestResult {
    // test-conformance.R:116-128 (a forest on labels, feature_importances by fit keyword, float64 weights), with
    // integer labels: the core encodes them, keeps classes_ in their dtype and predicts them back (text labels are not
    // taken: the C library takes numeric labels only)
    let x = smoke_x();
    let view = MatrixView::new(&x, 12, 3)?;
    let y: Vec<i64> = (0..12).map(|i| if i < 6 { 20 } else { 10 }).collect();
    let mut rf = RandomForestClassifier::builder().n_estimators(5).random_state(Some(1)).build()?;
    rf.fit_with(view, &y, &Options::new().keyword("feature_importances", true))?;
    match rf.classes_()? {
        Labels::I64(c) => assert_eq!(c, vec![10, 20]),
        other => panic!("classes_ is {other:?}"),
    }
    match rf.predict(view)? {
        Labels::I64(p) => assert!(p.len() == 12 && p.iter().all(|&l| l == 10 || l == 20)),
        other => panic!("predict gave {other:?}"),
    }
    let imp = rf.feature_importances_()?;
    assert_eq!(imp.as_slice().len(), 3);
    assert!((imp.as_slice().iter().map(|&v| f64::from(v)).sum::<f64>() - 1.0).abs() <= 1e-4);
    // float64 and float32 weights of the same values give the same model (the core casts float64 once)
    let w64: Vec<f64> = (0..12).map(|i| [1.0, 2.0, 3.0][i % 3]).collect();
    let w32: Vec<f32> = w64.iter().map(|&v| v as f32).collect();
    let target: Vec<f64> = (1..=12).map(f64::from).collect();
    let mut a = RandomForestRegressor::builder().n_estimators(5).random_state(Some(1)).build()?;
    a.fit_with(view, &target, &Options::new().sample_weight(&w64))?;
    let mut b = RandomForestRegressor::builder().n_estimators(5).random_state(Some(1)).build()?;
    b.fit_with(view, &target, &Options::new().sample_weight(&w32))?;
    assert_eq!(a.predict(view)?, b.predict(view)?);
    Ok(())
}

#[test]
fn text_labels_fit_predict_score_and_save_restore() -> TestResult {
    // capi/mojolearn_core.h "THE LABELS RULE": the strings packed once, the core sorts them by code point ("dog" 0x64
    // < "élan" 0xC3: classes_ written out, not computed here), predict answers the class index read through classes_
    let x = smoke_x();
    let view = MatrixView::new(&x, 12, 3)?;
    let names: Vec<&str> = (0..12).map(|i| if i < 6 { "élan" } else { "dog" }).collect();
    let y = PackedText::new(&names)?;
    assert_eq!(y.len(), 12);
    let mut rf = RandomForestClassifier::builder().n_estimators(5).random_state(Some(1)).build()?;
    rf.fit(view, &y)?;
    match rf.classes_()? {
        Labels::Text(c) => assert_eq!(c.iter().collect::<Vec<_>>(), vec!["dog", "élan"]),
        other => panic!("classes_ is {other:?}"),
    }
    let p = match rf.predict(view)? {
        Labels::Text(p) => p,
        other => panic!("predict gave {other:?}"),
    };
    assert_eq!(p.len(), 12);
    assert!(p.iter().all(|l| l == "dog" || l == "élan"));
    assert!(p.indices().iter().all(|&i| i == 0 || i == 1));
    // two groups ten apart: the forest separates them, so its score on its own labels is a fraction it computes
    let s = rf.score(view, &y)?;
    assert!((0.0..=1.0).contains(&s), "{s}");
    // save / restore through bytes: classes_ travels as TEXT and the restored forest predicts the same strings
    let bytes = rf.save_state()?.to_bytes()?;
    let back = RandomForestClassifier::restore_state(&SavedState::from_bytes(&bytes)?)?;
    assert_eq!(back.predict(view)?, Labels::Text(p));
    // a label holding a NUL byte cannot be passed (the NUL ends a C text): refused here, in the core's form
    let e = PackedText::new(&["a\0b"]).expect_err("a NUL byte is refused");
    assert_eq!(e.kind(), &ErrorKind::ValueError);
    Ok(())
}

#[test]
fn save_and_restore_keep_the_fit() -> TestResult {
    let x = smoke_x();
    let view = MatrixView::new(&x, 12, 3)?;
    let mut km = KMeans::builder().n_clusters(2).random_state(7).build()?;
    km.fit(view)?;
    let back = KMeans::restore_state(&SavedState::from_bytes(&km.save_state()?.to_bytes()?)?)?;
    assert_eq!(km.predict(view)?, back.predict(view)?);
    assert_eq!(km.cluster_centers_()?, back.cluster_centers_()?);
    // integer labels come back as integer labels
    let y: Vec<i64> = (0..12).map(|i| if i < 6 { 20 } else { 10 }).collect();
    let mut rf = RandomForestClassifier::builder().n_estimators(5).random_state(Some(1)).build()?;
    rf.fit(view, &y)?;
    let back = rf.save_state()?.restore()?;
    match back.call("predict", view, None, &Options::new())? {
        Output::Labels(l) => assert_eq!(l, rf.predict(view)?),
        other => panic!("predict gave {other:?}"),
    }
    // a state of another estimator is refused by a typed restore
    let e = KMeans::restore_state(&rf.save_state()?).expect_err("a forest is no KMeans");
    assert_eq!(e.kind(), &ErrorKind::TypeError);
    // bytes that are no saved state are refused in words, never a panic
    let refused_in_words = |got: mojolearn::Result<SavedState>, what: &str| match got {
        Ok(_) => panic!("{what}: read as a saved state"),
        Err(e) => {
            assert_eq!(e.kind(), &ErrorKind::ValueError, "{what}: {e}");
            assert!(e.message().starts_with("these bytes are no saved state: "), "{what}: {e}");
        }
    };
    refused_in_words(SavedState::from_bytes(b"not a state"), "a foreign buffer");
    let whole = km.save_state()?.to_bytes()?;
    let back = SavedState::from_bytes(&whole)?;
    assert_eq!(back.estimator(), "KMeans");
    // EVERY shorter prefix (a truncated file, at any byte) is refused, never read as a state
    for n in 0..whole.len() {
        refused_in_words(SavedState::from_bytes(whole.get(..n).unwrap_or_default()), &format!("the first {n} bytes"));
    }
    // a byte after the end, the other byte order's mark, another format version: refused
    let mut longer = whole.clone();
    longer.push(0);
    refused_in_words(SavedState::from_bytes(&longer), "a trailing byte");
    let magic = b"MOJOLEARN-RS-STATE-1".len();
    let mut other_order = whole.clone();
    if let Some(mark) = other_order.get_mut(magic) {
        *mark = if *mark == 1 { 2 } else { 1 };
    }
    refused_in_words(SavedState::from_bytes(&other_order), "the other byte order");
    let mut other_version = whole.clone();
    if let Some(v) = other_version.get_mut(magic - 1) {
        *v = b'2';
    }
    refused_in_words(SavedState::from_bytes(&other_version), "format version 2");
    Ok(())
}

#[test]
fn a_nested_estimator_is_locked_while_another_thread_uses_it() -> TestResult {
    // capi/mojolearn_core.h "THREADS": "A nested handle given to a construction is read ... during the call: do not
    // free or fit that nested state on another thread during it". A StateRef carries its state's use lock: the owner
    // fits and drops it on one thread while another thread passes it, and every construction ends in the core's words
    // (n_clusters takes no estimator: refused at construction or at fit, as the test above), never a crash or a hang.
    let x = smoke_x();
    let view = MatrixView::new(&x, 12, 3)?;
    let x_owner = x.clone();
    let mut nested = KMeans::builder().n_clusters(2).random_state(7).build()?;
    let given = nested.as_estimator().state_ref();
    let owner = std::thread::spawn(move || -> TestResult {
        let view = MatrixView::new(&x_owner, 12, 3)?;
        for _ in 0..20 {
            nested.fit(view)?;
        }
        drop(nested); // freed while the other thread may still pass `given`: it waits for the use lock
        Ok(())
    });
    for _ in 0..20 {
        let got = KMeans::builder()
            .set("n_clusters", Value::Estimator(Nested::State(given.clone())))
            .build()
            .and_then(|mut m| m.fit(view));
        // TypeError while the nested state lives; once the owner dropped it, the state table's freed-handle refusal
        // (whichever check the core makes first): a refusal in words either way
        let e = got.expect_err("n_clusters takes no estimator");
        assert!(!e.text().is_empty());
    }
    match owner.join() {
        Ok(r) => r?,
        Err(_) => panic!("the owner thread panicked"),
    }
    // an estimator given ITSELF as a value: its use lock is taken once (no deadlock), the core refuses in words
    let mut km = KMeans::builder().n_clusters(2).build()?;
    let me = km.as_estimator().state_ref();
    let got = km
        .as_estimator_mut()
        .set_params(&Params::new().with("n_clusters", Value::Estimator(Nested::State(me))))
        .and_then(|()| km.fit(view));
    let e = got.expect_err("n_clusters takes no estimator");
    assert_eq!(e.kind(), &ErrorKind::TypeError, "{e}");
    Ok(())
}

#[test]
fn a_query_method_is_sized_by_the_core() -> TestResult {
    // the two-call protocol: predict_log_proba (a query of predict) is asked with its own flags and answers the
    // classes' columns (the header: "predict_log_proba as predict_proba"), never predict's one column
    let x = smoke_x();
    let view = MatrixView::new(&x, 12, 3)?;
    let codes: Vec<i32> = (0..12).map(|i| if i < 6 { 0 } else { 1 }).collect();
    let mut lda = Estimator::new("LinearDiscriminantAnalysis", &Params::new())?;
    lda.fit(view, Some(Target::codes(&codes, 2)), &Options::new())?;
    let shape = |o: Output| match o {
        Output::F32(m) => (m.rows(), m.cols()),
        Output::F64(m) => (m.rows(), m.cols()),
        other => panic!("gave {other:?}"),
    };
    assert_eq!(shape(lda.call("predict_proba", view, None, &Options::new())?), (12, 2));
    assert_eq!(shape(lda.call("predict_log_proba", view, None, &Options::new())?), (12, 2));
    Ok(())
}

#[test]
fn get_param_reads_a_text_of_any_length() -> TestResult {
    // the length protocol through the runtime (ask the length, then a buffer of length + 1); the raw refusal of a short
    // buffer is tests/text_buffer.rs

    let rf = RandomForestClassifier::builder().build()?;
    assert_eq!(rf.as_estimator().get_param("criterion")?, ParamValue::Text("gini".to_owned()));
    Ok(())
}

#[test]
fn an_attribute_by_name_and_an_unknown_one() -> TestResult {
    let x = smoke_x();
    let view = MatrixView::new(&x, 12, 3)?;
    let mut km = KMeans::builder().n_clusters(2).random_state(7).build()?;
    km.fit(view)?;
    match km.as_estimator().attribute("cluster_centers_")? {
        Attribute::F32(m) => assert_eq!((m.rows(), m.cols()), (2, 3)),
        other => panic!("cluster_centers_ is {other:?}"),
    }
    let e = km.as_estimator().attribute("no_such_attribute_").expect_err("unknown attribute");
    assert_eq!(e.kind(), &ErrorKind::AttributeError, "{e}");
    Ok(())
}

/// lane adapt2: one light case per second-wave form (tuple texts, held arrays borrowed and stepped in place, a class's
/// constant and a construction value as attributes, digest of a value of any structure).
#[test]
fn the_second_wave_forms() -> TestResult {
    use mojolearn::{ArrayRef, ConstantLR, DigestValue, SGD};
    assert_eq!(
        Value::tuple_texts(&[&["w", "1"][..], &["b", "2"][..]]),
        Value::Texts(vec!["w\u{1f}1".to_owned(), "b\u{1f}2".to_owned()])
    );

    let mut p = vec![0.5f32, -1.0, 0.25];
    let mut g = vec![0.25f32, 0.5, -0.5];
    {
        let opt = SGD::builder().lr(0.5).build(&[ArrayRef::inout(&mut p, &[3])?])?;
        opt.step(&[ArrayRef::inout(&mut g, &[3])?], &Options::new())?;
        assert_eq!(opt.momentum()?, ParamValue::Float(0.0));
    }
    assert_eq!(p, vec![0.375f32, -1.25, 0.5]);

    assert_eq!(ConstantLR::builder().build()?.kind(), "constant");

    let raw = [1u8, 2];
    let value = DigestValue::List(vec![
        DigestValue::None,
        DigestValue::Int(3),
        DigestValue::Text("ab".to_owned()),
        DigestValue::Dict(vec![(DigestValue::Text("k".to_owned()), DigestValue::Array(ArrayRef::of(&raw, &[2])?))]),
    ]);
    mojolearn::functions::digest(&value).call()?;
    Ok(())
}

#[test]
fn an_estimator_moves_between_threads() -> TestResult {
    fn send<T: Send>() {}
    send::<Estimator>();
    send::<KMeans>();
    // moved to another thread, fitted and dropped there (freed once, on that thread)
    let x = smoke_x();
    let handle = std::thread::spawn(move || -> TestResult {
        let view = MatrixView::new(&x, 12, 3)?;
        let mut km = KMeans::builder().n_clusters(2).random_state(7).build()?;
        km.fit(view)?;
        let moved = std::thread::spawn(move || km.n_features_in_());
        match moved.join() {
            Ok(n) => assert_eq!(n?, 3),
            Err(_) => panic!("the thread holding the moved estimator panicked"),
        }
        Ok(())
    });
    match handle.join() {
        Ok(r) => r,
        Err(_) => panic!("the test thread panicked"),
    }
}
