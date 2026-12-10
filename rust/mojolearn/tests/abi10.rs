// SPDX-License-Identifier: Apache-2.0
//! Hand tests of what interface version 10 added to the runtime (lane A3-RUST), one per capability; each fails when the
//! capability is wrong. Expectations are properties (two runs agree, a round trip predicts the same, a refit is sized by
//! its own X, the core's words for a refusal), never a number computed here as a reference. The KMeans fixture is the R
//! smoke fixture (r/mojolearn/tests/testthat/helper-data.R:16-23).

use mojolearn::{
    column, core_version, ArrayData, DecisionTreeClassifier, Estimator, FunctionOutput, GaussianMixture, KFold, KMeans,
    Labels, MatrixView, Mode, Output, Options, PackedText, ParamValue, Params, RandomForestClassifier, SparseMatrix,
    StandardScaler, Target, Value, View,
};

type TestResult = Result<(), mojolearn::Error>;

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

fn fitted_kmeans(x: &[f64]) -> Result<KMeans, mojolearn::Error> {
    let mut km = KMeans::builder().n_clusters(2).random_state(7).build()?;
    km.fit(MatrixView::new(x, 12, 3)?)?;
    Ok(km)
}

fn hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

#[test]
fn the_library_answers_its_version() -> TestResult {
    let v = core_version()?;
    assert!(!v.is_empty() && v.chars().next().is_some_and(|c| c.is_ascii_digit()), "{v:?}");
    Ok(())
}

#[test]
fn the_one_process_lock_lets_every_family_run_from_many_threads() {
    // ABI 10 decision (b), wave 6 decision 5: one process-wide lock for every kind without GIL_FREE, taken by the core
    // itself (core/process_lock.mojo); two families from several threads at once must finish (a lock taken twice, or an
    // order inverted against a state lock, hangs or fails here)
    let x = smoke_x();
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..4)
            .map(|t| {
                let x = &x;
                s.spawn(move || -> TestResult {
                    for _ in 0..10 {
                        if t % 2 == 0 {
                            let km = fitted_kmeans(x)?;
                            assert_eq!(km.predict(MatrixView::new(x, 12, 3)?)?.rows(), 12);
                        } else {
                            let mut sc = StandardScaler::builder().build()?;
                            sc.fit(MatrixView::new(x, 12, 3)?)?;
                            assert_eq!(sc.transform(MatrixView::new(x, 12, 3)?)?.cols(), 3);
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        for w in workers {
            match w.join() {
                Ok(r) => r.expect("every call of every thread succeeds"),
                Err(_) => panic!("a worker panicked"),
            }
        }
    });
}

#[test]
fn a_refit_output_is_sized_by_its_own_x() -> TestResult {
    // MOJOLEARN_SIZE_FIT_OUTPUT: fit_transform on 3 columns, then on 5: the second output has 5 columns (a size asked
    // of the last fit would give 3)
    let x3 = smoke_x();
    let x5: Vec<f64> = (0..60).map(|i| (i % 7) as f64).collect();
    let mut sc = StandardScaler::builder().build()?;
    let a = sc.fit_transform(MatrixView::new(&x3, 12, 3)?)?;
    let b = sc.fit_transform(MatrixView::new(&x5, 12, 5)?)?;
    assert_eq!((a.rows(), a.cols()), (12, 3));
    assert_eq!((b.rows(), b.cols()), (12, 5));
    Ok(())
}

#[test]
fn the_training_digest_and_the_column_used() -> TestResult {
    let x = smoke_x();
    let (a, b) = (fitted_kmeans(&x)?, fitted_kmeans(&x)?);
    let col = column()?;
    assert_eq!(a.runtime_numeric_mode()?, col.mode);
    assert_eq!(a.runtime_vendor()?, col.vendor);
    assert_eq!(a.as_estimator().used()?, col);
    if col.mode == Mode::Fast {
        assert!(a.training_digest().is_err(), "fast promises no identical bits: no training digest");
    } else {
        let (ta, tb) = (a.training_digest()?, b.training_digest()?);
        assert!(hex64(&ta), "{ta:?}");
        assert_eq!(ta, tb);
        assert_ne!(ta, a.digest()?, "the training digest hashes the training records, not the fitted attributes");
    }
    Ok(())
}

#[test]
fn a_model_file_round_trips_through_bytes_and_a_path() -> TestResult {
    let x = smoke_x();
    let view = MatrixView::new(&x, 12, 3)?;
    let km = fitted_kmeans(&x)?;
    let bytes = km.save_bytes()?;
    assert!(!bytes.is_empty());
    let tag = Estimator::model_format(&bytes)?;
    assert!(tag.starts_with("mojolearn"), "{tag:?}");
    let back = KMeans::load_bytes(&bytes, None)?;
    assert_eq!(back.predict(view)?, km.predict(view)?);
    let path = std::env::temp_dir().join(format!("mojolearn-rust-abi10-{}.model", std::process::id()));
    km.save_to(&path)?;
    let from_path = KMeans::load_from(&path, None);
    let _ = std::fs::remove_file(&path);
    assert_eq!(from_path?.predict(view)?, km.predict(view)?);
    // a loaded model's saved state is the core's state blob, as any state's (wire5-gen, rows 15 / 21: the Rust-only
    // saved state that refused a loaded model is gone; this line asserted that refusal and failed since): it restores
    // a KMeans that predicts as the loaded one does
    let restored = KMeans::restore_state(&back.to_saved_state()?)?;
    assert_eq!(restored.predict(view)?, back.predict(view)?);
    // a file of another family is refused in words (TypeError), the loaded state freed
    let e = StandardScaler::load_bytes(&bytes, None).expect_err("a KMeans file is no StandardScaler");
    assert_eq!(e.kind(), &mojolearn::ErrorKind::TypeError);
    // cut bytes: the core's reader refuses them in its words
    assert!(KMeans::load_bytes(&bytes[..bytes.len() / 2], None).is_err());
    Ok(())
}

#[test]
fn a_loaded_text_classifier_predicts_its_strings() -> TestResult {
    // a model file keeps classes_; the loaded state's labels are read once at load, so predict maps the core's class
    // indices through them as after a fit
    let x = smoke_x();
    let view = MatrixView::new(&x, 12, 3)?;
    let names: Vec<&str> = (0..12).map(|i| if i < 6 { "low" } else { "high" }).collect();
    let y = PackedText::new(&names)?;
    let mut rf = RandomForestClassifier::builder().n_estimators(5).random_state(Some(0)).build()?;
    rf.fit(view, &y)?;
    let back = RandomForestClassifier::load_bytes(&rf.save_bytes()?, None)?;
    match (rf.predict(view)?, back.predict(view)?) {
        (Labels::Text(a), Labels::Text(b)) => assert_eq!(a.to_vec(), b.to_vec()),
        other => panic!("expected text labels from both, got {other:?}"),
    }
    Ok(())
}

#[test]
fn a_clone_is_unfitted_with_the_same_parameters() -> TestResult {
    let x = smoke_x();
    let km = fitted_kmeans(&x)?;
    let mut twin = km.clone_unfitted()?;
    assert_eq!(twin.as_estimator().get_param("n_clusters")?, ParamValue::Int(2));
    assert!(twin.predict(MatrixView::new(&x, 12, 3)?).is_err(), "a clone is unfitted");
    twin.fit(MatrixView::new(&x, 12, 3)?)?;
    if column()?.mode == Mode::Identical {
        assert_eq!(twin.digest()?, km.digest()?);
    }
    Ok(())
}

#[test]
fn an_attribute_a_setting_shapes_answers_the_states_rank() -> TestResult {
    // GaussianMixture's covariances_ (decision (f)): [k, d] for covariance_type='diag', [k, d, d] for 'full'
    let x = smoke_x();
    let mut diag = GaussianMixture::builder().n_components(2).covariance_type("diag").random_state(0).build()?;
    diag.fit(MatrixView::new(&x, 12, 3)?)?;
    assert_eq!(diag.covariances_()?.shape(), &[2, 3]);
    let mut full = GaussianMixture::builder().n_components(2).covariance_type("full").random_state(0).build()?;
    full.fit(MatrixView::new(&x, 12, 3)?)?;
    let c = full.covariances_()?;
    assert_eq!(c.shape(), &[2, 3, 3]);
    let n = match c.data() {
        ArrayData::F32(v) => v.len(),
        ArrayData::F64(v) => v.len(),
        other => panic!("covariances_ as {other:?}"),
    };
    assert_eq!(n, 18);
    assert_eq!(full.as_estimator().attribute_shape("covariances_")?, vec![2, 3, 3]);
    Ok(())
}

#[test]
fn a_handle_valued_read_of_another_attribute_is_refused_in_words() -> TestResult {
    // mojolearn_estimator_result: "An attribute that is not handle-valued is refused in words"; nothing leaks or
    // panics (the manifest marks no handle-valued attribute yet: the positive case is owed to the first one)
    let km = fitted_kmeans(&smoke_x())?;
    let e = km.as_estimator().attribute_estimators("cluster_centers_").expect_err("not handle-valued");
    assert!(!e.text().is_empty());
    Ok(())
}

#[test]
fn get_param_answers_the_elements_of_a_tuple_and_a_dict() -> TestResult {
    let mm = Estimator::new("MinMaxScaler", &Params::new().with("feature_range", vec![0.0, 2.0]))?;
    assert_eq!(mm.get_param("feature_range")?, ParamValue::Numbers(vec![0.0, 2.0]));
    let weights = mojolearn::Dict::Numbers(vec![(0.0, 1.0), (1.0, 3.0)]);
    let lr = Estimator::new("LogisticRegression", &Params::new().with("class_weight", weights.clone()))?;
    assert_eq!(lr.get_param("class_weight")?, ParamValue::Dict(weights));
    Ok(())
}

#[test]
fn integers_and_texts_values_pack_and_a_nul_is_refused() {
    // MOJOLEARN_VALUE_INTEGERS / _TEXTS (decision (c)): a text with a NUL byte cannot be passed and is refused here,
    // before any call; an unknown keyword carrying either kind is refused by the core in Python's words (so the packed
    // value reached it)
    let e = Estimator::new("KMeans", &Params::new().with("bogus", Value::texts(&["a\0b"]))).expect_err("a NUL");
    assert_eq!(e.kind(), &mojolearn::ErrorKind::ValueError);
    for v in [Value::integers(&[1, 2, i64::MAX]), Value::texts(&["a", "b"])] {
        let e = Estimator::new("KMeans", &Params::new().with("bogus", v)).expect_err("unknown keyword");
        assert_eq!(e.kind(), &mojolearn::ErrorKind::TypeError, "{e}");
    }
}

#[test]
fn a_splitter_gives_its_folds_as_pairs() -> TestResult {
    // a RESULT method (split, thin4-g1: its (train, test) pairs) and an X-less one (get_n_splits): KFold(3) over 12 rows
    // puts every row in one test fold
    let x = smoke_x();
    let kf = KFold::builder().n_splits(3).build()?;
    let folds = kf.split(Some(View::from(MatrixView::new(&x, 12, 3)?)), None)?;
    assert_eq!(folds.len(), 3);
    let mut seen = Vec::new();
    for (_train, test) in &folds {
        match test.data() {
            ArrayData::I64(t) => seen.extend_from_slice(t),
            other => panic!("split's test rows: {other:?}"),
        }
    }
    seen.sort_unstable();
    assert_eq!(seen, (0..12).collect::<Vec<i64>>());
    let n = kf.get_n_splits(None, None)?;
    let count = n.iter().find_map(|(_, o)| match o {
        FunctionOutput::Scalar(v) => Some(*v),
        FunctionOutput::Array(a) => match a.data() {
            ArrayData::I64(v) => v.first().map(|&c| c as f64),
            ArrayData::F64(v) => v.first().copied(),
            _ => None,
        },
        _ => None, // (texts, fields and the nested forms the core answers: not a count)
    });
    assert_eq!(count, Some(3.0));
    Ok(())
}

#[test]
fn a_method_without_x_is_called_with_x_null() -> TestResult {
    // DecisionTreeClassifier.get_depth(): "A method without X ... takes x NULL"; two separable groups: depth 1
    let x = smoke_x();
    let y: Vec<i32> = (0..12).map(|i| i32::from(i >= 6)).collect();
    let mut tree = DecisionTreeClassifier::builder().random_state(Some(0)).build()?;
    tree.fit(MatrixView::new(&x, 12, 3)?, Target::codes(&y, 2))?;
    assert_eq!(tree.get_depth()?, 1.0);
    match tree.as_estimator().call_without_x("get_n_leaves", None, &Options::new())? {
        Output::Scalar(n) => assert_eq!(n, 2.0),
        other => panic!("get_n_leaves gave {other:?}"),
    }
    Ok(())
}

#[test]
fn a_sparse_matrix_is_checked_here_and_reaches_the_core_by_its_descriptor() -> TestResult {
    // the lengths only the adapter can check: a CSR of 3 rows needs 4 pointer words, and one value per stored entry
    let (indptr, indices, data) = ([0i64, 1, 2, 3], [0i32, 1, 2], [1.0f64, 2.0, 3.0]);
    assert!(SparseMatrix::csr(3, 3, &indptr[..3], &indices, Some(&data[..])).is_err());
    assert!(SparseMatrix::csr(3, 3, &indptr, &indices, Some(&data[..2])).is_err());
    let sp = SparseMatrix::csr(3, 3, &indptr, &indices, Some(&data[..]))?.canonical();
    assert_eq!((sp.rows(), sp.cols(), sp.nnz()), (3, 3, 3));
    // a method that does not take a sparse X refuses the descriptor in the core's words (never reads it as dense)
    let mut km = KMeans::builder().n_clusters(2).build()?;
    let e = km.fit(View::from(&sp)).expect_err("KMeans takes no sparse X");
    assert!(!e.text().is_empty());
    Ok(())
}

#[test]
fn a_sequence_batch_is_rows_by_steps_times_features() -> TestResult {
    let data = [0.5f32; 2 * 3 * 4];
    let v = View::sequences(&data, 2, 3, 4)?;
    assert_eq!((v.rows(), v.cols()), (2, 12));
    assert!(View::sequences(&data, 2, 3, 5).is_err(), "24 elements are not 2 x 3 x 5");
    assert!(View::sequences(&data, 24, 0, 1).is_err(), "a batch has at least one step");
    Ok(())
}
