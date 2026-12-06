// SPDX-License-Identifier: Apache-2.0

// Package mojolearn is the Go interface to Mojolearn: scikit-learn style estimators and functions whose work runs
// in the Mojolearn core library, on the CPU or on a GPU.
//
// In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.
//
// # Estimators
//
// Every estimator is a type with a constructor and one option per parameter, named after the Python class and its
// parameters. Only the options you give are sent; every other parameter takes its usual default.
//
//	x := mojolearn.NewMatrix[float32](100, 3) // fill x.Data, row after row
//	km, err := mojolearn.NewKMeans(mojolearn.KMeansNClusters(3), mojolearn.KMeansRandomState(0))
//	if err != nil {
//		log.Fatal(err)
//	}
//	defer km.Close()
//	if err := km.Fit(x); err != nil {
//		log.Fatal(err)
//	}
//	labels, err := km.Predict(x)  // a *Matrix[int32]: the cluster of each row
//	centers, err := km.ClusterCenters()
//	digest, err := km.Digest()    // 64 hex digits identifying the fitted model
//
// A method of the Python class is a method of the same name in Go (fit_predict is FitPredict); a fitted
// attribute is a method too (cluster_centers_ is ClusterCenters), and Attribute reads any of them by its Python
// name. A method's keyword arguments are options of their own (RandomForestClassifierFitFeatureImportances), and
// SampleWeight gives a fit one weight per row. Any parameter or keyword can also be given by name with With or
// Keyword.
//
// A classifier takes its labels as numbers of any of the four element types, or as text (Labels, a []string):
// it keeps them as classes, sorted as Python sorts them, and Predict returns them in the same kind (a
// *Matrix[float64] for float labels, a *Matrix[int64] for integer ones, Labels for text). Score takes the labels
// the same way.
//
//	y := mojolearn.Labels{"cat", "dog", "cat"} // one label per row of x
//	err = forest.Fit(x, y)
//	pred, err := forest.Predict(x) // Labels
//
// # Saving a model
//
// Save exports a fitted model as plain data (a SavedState: its fitted blocks, the options it was made with and its
// class labels), and Restore<Estimator> (RestoreKMeans, ...) makes it again; the restored model predicts, scores and
// digests as the saved one did. MarshalBinary and WriteFile give the model file the Python package's save writes,
// and Load<Estimator> and Load<Estimator>File read one (a file the Python package saved too). Clone is
// scikit-learn's clone, SetParams its set_params (a fitted model keeps its fit), and Param reads a parameter's value
// as get_params does.
//
// # Arrays
//
// A Matrix is dense and row-major, of float32, float64, int32 or int64. The library reads it where it is: nothing
// is copied on the Go side. A float32 matrix is read as it is; a matrix of another element type is converted once
// inside the library, for that call. Outputs are allocated once on the Go side and written by the library. The
// library keeps no reference to your arrays after a call returns, so they are yours again at once.
//
// # Errors
//
// When the library refuses a call, the error is an *Error. Its Text is the full message, the same words the
// Python package raises ("ValueError: ..."), and its Kind is the class word at its start ("ValueError"). A refusal
// never panics.
//
// # Models, Close and goroutines
//
// Close frees a model; it may be called twice, and every later call on the model returns an *Error. A model that
// is no longer reachable is freed by the garbage collector too, but calling Close is the way to free it at a known
// time. A model may be shared between goroutines: its calls run one at a time. Different models run at the same
// time when their estimator allows it, and one call at a time in the process otherwise; models are made and closed
// at any time on any goroutine.
//
// # Devices and numeric modes
//
// A program runs on the library it is linked with: the CPU library, or a GPU library in its numeric mode. Column
// says which. An estimator's device option may name that device or be left unset; numeric_mode="fast" asked of an
// identical library runs its identical kernels.
package mojolearn
