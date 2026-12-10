// SPDX-License-Identifier: Apache-2.0

// Package mojolearn is the Go interface to Mojolearn (beta): scikit-learn style estimators and functions whose work
// runs in the Mojolearn core library, on the CPU or on a GPU.
//
// In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.
//
// # Estimators
//
// Every estimator is a type named after the Python class, with a constructor that takes its parameters by their
// Python names: Set(name, v) (nil for Python's None). Its table <Name>Params lists them, one row each (the name, the
// Go type it takes, the default as Python writes it, the doc). Only the parameters you give are sent; every other
// takes its usual default.
//
//	x := mojolearn.NewMatrix[float32](100, 3) // fill x.Data, row after row
//	km, err := mojolearn.NewKMeans(mojolearn.Set("n_clusters", 3), mojolearn.Set("random_state", 0))
//	if err != nil {
//		log.Fatal(err)
//	}
//	defer km.Release()
//	if err := km.Fit(x); err != nil {
//		log.Fatal(err)
//	}
//	labels, err := km.Predict(x)  // a *Matrix[int32]: the cluster of each row
//	centers, err := km.ClusterCenters()
//	digest, err := km.FittedDigest() // 64 hex digits identifying the fitted model
//
// A method of the Python class is a method of the same name in Go (fit_predict is FitPredict); a fitted
// attribute is a method too (cluster_centers_ is ClusterCenters), and Attribute reads any of them by its Python
// name. A generated method keeps the core's name: the model's own methods (Release, ToSavedState, FittedDigest,
// RuntimeVendor, RuntimeNumericMode, AttributeModels, ...) are named so that no Python name meets them. Two Python
// names of one class that give one Go name are told apart by the core name (Conv2d's forward_tensor, Python's second
// forward, is ForwardTensor), else the later one takes the suffix Method or Attr (DRLearner's ate_ beside its method
// Ate is AteAttr), as does an attribute named model or model_ (Go's embedded Model field: ModelAttr). A method's keyword arguments are given with Arg(name, v), listed in the method's table
// (<Name><Method>Keywords: RandomForestClassifierFitKeywords), and SampleWeight gives a fit one weight per row. Any
// parameter or keyword can also be given as a Value with With or Keyword.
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
// # Saving a model
//
// ToSavedState exports a fitted model as plain data (a SavedState: its fitted blocks, the options it was made with and its
// class labels), and Restore<Estimator> (RestoreKMeans, ...) makes it again; the restored model predicts, scores and
// digests as the saved one did. MarshalBinary and WriteFile give the model file the Python package's save writes,
// and Load<Estimator> and Load<Estimator>File read one (a file the Python package saved too; a file of another
// class is refused). Load reads a file of any class and returns it as its own type. Clone is scikit-learn's clone,
// SetParams its set_params (a fitted model keeps its fit), and Param reads a parameter's value as get_params does.
// A fitted attribute that holds estimators (best_estimator_, estimators_) gives new models of their own classes.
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
// When the library refuses a call, the error is an *Error. Its Text is the full message, the same words the
// Python package raises ("ValueError: ..."), and its Kind is the class word at its start ("ValueError"). A refusal
// never panics.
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
