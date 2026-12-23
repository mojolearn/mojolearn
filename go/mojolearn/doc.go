// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// Package mojolearn provides bitwise-identical machine learning across GPU and CPU vendors.
//
// By default, Mojolearn produces bitwise-identical training and inference results across Apple M-series,
// NVIDIA and AMD GPUs and Arm and x86-64 CPUs. This goes beyond same-device determinism. Two GPUs can
// each produce repeatable results and still disagree with each other. Mojolearn offers over 100 machine
// learning algorithms, including neural networks, classification, regression, clustering, gradient
// boosting, time series analysis and statistical methods. Train and deploy models directly from Go
// applications through cgo. No Python installation is required. Mojolearn puts laptop and desktop GPUs
// to work on classical machine learning. In a benchmark on an M4 MacBook, Mojolearn trained
// gradient-boosted decision trees over 3× as fast per tree as CatBoost running on the CPU. Mojolearn
// also offers a fast mode for faster training and inference without guaranteeing bitwise identity across
// devices. Develop and test a model in Python on a laptop and deploy it in Go on an NVIDIA or AMD GPU.
// Using the same machine learning implementation across languages and hardware helps reduce
// training-serving skew.
//
// # Installing
//
// The package compiles against the Mojolearn library's header and links the library through cgo (a C compiler is
// needed; the library is built for macOS on Apple silicon and Linux on x86-64), so the library is installed first:
// with Homebrew (brew install mojolearn/tap/mojolearn), then go get github.com/mojolearn/mojolearn/go/mojolearn;
// nothing needs setting, and the program finds the library at run time by itself. The release's native archive
// unpacked into a directory of one's own needs MOJOLEARN_LIB_DIR=<that directory>/lib and mojolearn_env.sh; unpacked
// into /opt/mojolearn it needs nothing. README.md describes these, a development build and the GPU libraries.
//
// # Estimators
//
// Every estimator is a type named after the Python class, with a constructor that takes its parameters as a typed
// struct <Name>Params: one field per parameter (n_clusters is NClusters), each an Opt of the parameter's Go type.
// Some(v) gives a parameter, NoneOf[T]() gives Python's None, and a field left out is not sent: it takes its usual
// default. A misspelled field or a value of the wrong type does not compile. Each field's comment states the
// parameter's doc and its default; Set(name, v) gives a parameter by its Python name instead.
//
//	x := mojolearn.NewMatrix[float32](100, 3) // fill x.Data, row after row
//	km, err := mojolearn.NewKMeans(mojolearn.KMeansParams{NClusters: mojolearn.Some(3), RandomState: mojolearn.Some(mojolearn.Int(0))})
//	if err != nil {
//		log.Fatal(err)
//	}
//	defer km.Release()
//	if err := km.Fit(x); err != nil {
//		log.Fatal(err)
//	}
//	labels, err := km.Predict(x)       // a *Matrix[int32]: the cluster of each row
//	centers, err := km.ClusterCenters()
//	digest, err := km.IdentityDigest() // 64 hex digits identifying the fitted model
//
// A method of the Python class is a method of the same name in Go (fit_predict is FitPredict); a fitted
// attribute is a method too (cluster_centers_ is ClusterCenters), and Attribute reads any of them by its Python
// name. A generated method keeps the core's name: the model's own methods (Release, ToSavedState, IdentityDigest,
// RuntimeVendor, RuntimeNumericMode, AttributeModels, AttributeResult, ...) are named so that no Python name meets
// them. Two Python names of one class that give one Go name are told apart by the core name (Conv2d's
// forward_tensor, Python's second forward, is ForwardTensor), else the later one takes the suffix Method or Attr
// (DRLearner's ate_ beside its method Ate is AteAttr), as does an attribute named model or model_ (Go's embedded
// Model field: ModelAttr). A method's keyword arguments are the typed struct <Name><Method>Args, given with Args
// (rf.Fit(x, y, mojolearn.Args(mojolearn.RandomForestClassifierFitArgs{...}))) or one by name with Arg(name, v), and
// SampleWeight gives a fit one weight per row. Any parameter or keyword can also be given as a Value with With or
// Keyword. A method that answers the model itself in Python (Sequential's layer builders, compile) returns the model,
// and a fitted attribute that Python holds as a result object (cv_results_, best_params_) returns its fields by name
// (Outputs).
//
// A method Python answers with a tuple returns its parts in the same order (KNeighborsClassifier.Kneighbors returns
// the distances and the indices; one the call does not give, as distances with return_distance=False, is nil). A
// method whose outputs vary returns Outputs, read by name (Get; Sub for Python's result[a][b]; Items for a list).
// Python's container methods are Len, Items and At, and a callable estimator's __call__ is Call. A method that
// returns Python's result object (STL's fit and its DecomposeResult) returns a struct of the same name.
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
// The text labels of several outputs are a *LabelMatrix (one row per row of x, one column per output); Predict then
// returns a *LabelMatrix.
//
// # Saving a model
//
// ToSavedState exports a fitted model as plain data (a SavedState: its fitted blocks, the options it was made with and its
// class labels), and Restore<Estimator> (RestoreKMeans, ...) makes it again; the restored model predicts, scores and
// digests as the saved one did. MarshalBinary and WriteFile give the model file the Python package's save writes,
// and Load<Estimator> and Load<Estimator>File read one (a file the Python package saved too; a file of another
// class is refused). Load reads a file of any class and returns it as its own type. Clone is scikit-learn's clone,
// SetParams its set_params (a fitted model keeps its fit), Param reads one parameter's value as get_params does, and
// GetParams reads get_params(deep) whole, as Outputs by key (a nested estimator as EstimatorRefs, the handle given).
// Present reads any attribute's whole answer as Outputs, as Python presents it. A fitted attribute that holds
// estimators (best_estimator_, estimators_) gives new models of their own classes. A SavedState's Estimator is the
// class its blob holds.
//
// # Arrays
//
// A Matrix is dense and row-major, of float32, float64, int32 or int64 (and, where a function takes them, uint8,
// uint32, int8, complex64, complex128 or BFloat16). The library reads it where it is: nothing is copied on the Go
// side. A float32 matrix is read as it is; a matrix of another element type is converted once inside the library,
// for that call. Datetimes go as Times (NewTimes), converted once into nanoseconds. Outputs are allocated once on the
// Go side and written by the library; a function's out= option (Dst) has the library write into your array instead.
// The library keeps no reference to your arrays after a call returns, so they are yours again at once, with one
// exception: an array given to a constructor or to SetParams is kept, not copied, for the model's life. Do not
// change it until the model is closed or that parameter is set again.
//
// # Errors
//
// When the library refuses a call, the error is an *Error. Its Text is the message, the same words the Python
// package raises ("ValueError: ..."), and its Kind is the class word the library names ("ValueError"; "Error" when the
// message names none). Fields holds the named values a refusal carries (an import refusal's "source") and Problems
// the constructs an import refused. A refusal never panics.
//
// # Models, Release and goroutines
//
// Release frees a model; it may be called twice, and every later call on the model returns an *Error. A model that
// is no longer reachable is freed by the garbage collector too, but calling Release is the way to free it at a known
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
