// SPDX-License-Identifier: Apache-2.0

// THE WAVE-4 FORMS (hand-written, generic; lane forms-a, 2026-12-08; lane adapters-thin, 2026-12-09: the containers of
// ATTRIBUTES, the split and list function outputs, the folds layout and the digest encoder are the CORE's now, read
// with the one nested reader: runtime.go resultOutputs / attributeNested):
//   - OUTPUT CONTAINERS (plan output "container_form", the adapter's wrap this wave: a method output's tuple, a
//     function output kept in its caller's form, fold_sizes' rows, causal's band): a read presented in Go's natural
//     container: a slice of the stated item type ([]int64, []float64, []string; a tuple of mixed items []any), one
//     slice per row ([][]T); a STATE map keyed by another read (dictOf, plan "keyed_states").
//   - EXPLICIT FOLDS: (train, test) folds given as `cv`, sent as ONE TREE (FoldPairs).
//   - LENT FLOAT32 (ABI 15, the NN blocks' in-place state): a float32 array described to the core and, on a
//     construction, lent for the state's life (pinned by the model, as every lent value).
//   - mojolearn_estimator_get_param_times (ABI 15): a datetimes parameter's ticks in Go's unit (the core converts).
//   - mojolearn_estimator_attribute_shape_n (ABI 15): an attribute's full shape, up to MOJOLEARN_SHAPE_MAX extents.
//   - THE RECORD SENT AS ITS PARTS (parity-large-a W-b): a function argument given as a Record (read_smiles'
//     outputs) goes as its parts' arrays, the whole as absent.
//
// Cost (Care): a container is one pass over the elements of one read (per accessor call, as Python's per read); a
// split is views of the flat output (no copy); the folds words are one slice built once per value; nothing here runs
// per row of a fit or per call of a method beyond the read it presents.

package mojolearn

/*
#include <stdlib.h>
#include "mojolearn_core.h"
*/
import "C"

import (
	"fmt"
	"time"
	"unsafe"
)

// ---- (1) containers -------------------------------------------------------------------------------------------

// convertAll is src element by element in T (Go's conversion: an int64 of a float64 count, a float64 of an int32).
func convertAll[T int64 | float64, S float32 | float64 | int32 | int64 | uint8 | uint32 | int8](src []S) []T {
	if same, ok := any(src).([]T); ok {
		return same // already T: shared, no copy
	}
	out := make([]T, len(src))
	for i, e := range src { // small-loop(the elements of one read, once per accessor call)
		out[i] = T(e)
	}
	return out
}

// elementsOf is a read's elements in T, row-major (nil for an array of no numeric element type).
func elementsOf[T int64 | float64](a Array) []T {
	switch v := a.(type) {
	case *Matrix[float64]:
		return convertAll[T](v.Data)
	case *Matrix[float32]:
		return convertAll[T](v.Data)
	case *Matrix[int64]:
		return convertAll[T](v.Data)
	case *Matrix[int32]:
		return convertAll[T](v.Data)
	case *Matrix[uint8]:
		return convertAll[T](v.Data)
	case *Matrix[uint32]:
		return convertAll[T](v.Data)
	case *Matrix[int8]:
		return convertAll[T](v.Data)
	case *Tensor[float64]:
		return convertAll[T](v.Data)
	case *Tensor[float32]:
		return convertAll[T](v.Data)
	case *Tensor[int64]:
		return convertAll[T](v.Data)
	case *Tensor[int32]:
		return convertAll[T](v.Data)
	case *Bools:
		out := make([]T, len(v.Data))
		for i, b := range v.Data { // small-loop(the elements of one read)
			if b {
				out[i] = 1
			}
		}
		return out
	}
	return nil
}

// vectorOf is a read presented as Go's slice of T (plan.container_of "tuple" / "list" of one item type: fit_loop_'s
// counts, loss_curve_, kernel_size). Python's None is a nil slice.
func vectorOf[T int64 | float64](a Array) ([]T, error) {
	if a == nil {
		return nil, nil
	}
	if out := elementsOf[T](a); out != nil {
		return out, nil
	}
	return nil, newError("TypeError", fmt.Sprintf("mojolearn: a read of dtype %d is not a list of numbers", a.DType()))
}

// textsOf is a text read presented as Go's []string (a tuple of texts: ci_labels_). None: nil.
func textsOf(a Array) ([]string, error) {
	if a == nil {
		return nil, nil
	}
	if l, ok := a.(Labels); ok {
		return []string(l), nil
	}
	return nil, newError("TypeError", fmt.Sprintf("mojolearn: a read of dtype %d is not a list of texts", a.DType()))
}

// itemOf is one element in the plan's item type: "int" an int64, "bool" a bool, any other a float64.
func itemOf(v float64, item string) any {
	switch item {
	case "int":
		return int64(v)
	case "bool":
		return v != 0
	}
	return v
}

// tupleOf is a read presented as a tuple of mixed item types (plan item_types, cycled: fit_loop_'s (iterations,
// loss) is []any{int64, float64}). None: nil.
func tupleOf(a Array, items []string) ([]any, error) {
	if a == nil {
		return nil, nil
	}
	flat := elementsOf[float64](a)
	if flat == nil {
		return nil, newError("TypeError", fmt.Sprintf("mojolearn: a read of dtype %d is not a tuple of numbers",
			a.DType()))
	}
	out := make([]any, len(flat))
	for i, v := range flat { // small-loop(the items of one tuple)
		item := "float" // (no item types: as read, a number)
		if len(items) > 0 {
			item = items[i%len(items)]
		}
		out[i] = itemOf(v, item)
	}
	return out, nil
}

// rowWidth is the items per row of a "rows" container: width when given (the plan's item types, one per column),
// else the read's columns when it is rank 2, else pairs (model_selection's fold_sizes, n_train and n_test per fold, as
// Python's reshape(-1, 2); Python's rule, the core's for attributes).
func rowWidth(a Array, width int) int {
	if width > 0 {
		return width
	}
	// (a Go Matrix holds a vector as n x 1: one column reads as a vector here)
	if s := a.Shape(); len(s) == 2 && s[1] > 1 {
		return s[1]
	}
	return 2
}

// rowsOf is a read presented as one slice per row (plan "rows"): each row a view of the read's elements. None: nil.
func rowsOf[T int64 | float64](a Array, width int) ([][]T, error) {
	flat, err := vectorOf[T](a)
	if err != nil || flat == nil {
		return nil, err
	}
	w := rowWidth(a, width)
	out := make([][]T, 0, len(flat)/w)
	for at := 0; at+w <= len(flat); at += w { // small-loop(the rows of one read)
		out = append(out, flat[at:at+w:at+w])
	}
	return out, nil
}

// tupleRowsOf is a read presented as one tuple per row (optimizer_runs_: (iterations, evaluations, stop, lml)).
func tupleRowsOf(a Array, items []string, width int) ([][]any, error) {
	flat, err := tupleOf(a, items)
	if err != nil || flat == nil {
		return nil, err
	}
	w := rowWidth(a, width)
	out := make([][]any, 0, len(flat)/w)
	for at := 0; at+w <= len(flat); at += w { // small-loop(the rows of one read)
		out = append(out, flat[at:at+w:at+w])
	}
	return out, nil
}

// Windows is AN ANSWER READ A WINDOW AT A TIME (lane adapters-thin, leftover; the manifest's "iterated":
// LeavePOut.Split over SplitWindow): Python's generator as Go walks it. Next answers one window call's splits (at most
// chunk), each one (train, test) pair of int64 index arrays as the core answers them (lane thin3-g1: the window
// RESULT's pairs, no copy), and false past the last split. The total is the core's (one count call, made when it is
// made). Nothing is computed here.
type Windows struct {
	window func(start, count int64) (Outputs, error)
	total  int64
	chunk  int64
	start  int64
}

func newWindows(window func(start, count int64) (Outputs, error), total, chunk int64) *Windows {
	if chunk < 1 {
		chunk = 1
	}
	return &Windows{window: window, total: total, chunk: chunk}
}

// Next answers the next window's splits, each [2]Array{train, test}; ok false past the last split.
func (w *Windows) Next() (splits [][2]Array, ok bool, err error) {
	if w.start >= w.total {
		return nil, false, nil
	}
	out, err := w.window(w.start, w.chunk)
	w.start += w.chunk
	if splits, err = splitPairs(out, err); err != nil {
		return nil, false, err
	}
	return splits, true, nil
}

// splitPairs is a splitter's answer as its (train, test) splits (thin4-g1: every splitter's split and split_window,
// manifest "pairs"; Windows.Next too): the core's root "" LIST of TUPLEs of two arrays (the nested reader's one Output
// named ""), each pair the core's arrays (no copy, nothing cut here; deleted: the four flat outputs train / train_ends
// / test / test_ends). err is the call's, passed through.
func splitPairs(out Outputs, err error) ([][2]Array, error) {
	if err != nil {
		return nil, err
	}
	bad := func() error {
		return newError("RuntimeError", "mojolearn: the core answered a split that is not a list of (train, test) pairs")
	}
	root, found := out.Get("") // (the root comes first; a warnings entry, also named "", after it)
	if !found {
		return nil, bad()
	}
	splits := make([][2]Array, len(root.Items))
	// driver-loop: over the answer's splits
	for j, s := range root.Items {
		if len(s.Items) != 2 || s.Items[0].Array == nil || s.Items[1].Array == nil {
			return nil, bad()
		}
		splits[j] = [2]Array{s.Items[0].Array, s.Items[1].Array}
	}
	return splits, nil
}

// Total is the number of splits in all (the core's count).
func (w *Windows) Total() int64 { return w.total }

// countOf is the one count an output holds (its Scalar, or its array's one element): an iterated answer's total.
func countOf(o Outputs, name string) int64 {
	x, ok := o.Get(name)
	if !ok {
		return 0
	}
	if x.Array != nil {
		if w := elementsOf[int64](x.Array); len(w) > 0 {
			return w[0]
		}
	}
	return int64(x.Scalar)
}

// attributeNested is a CONTAINER ATTRIBUTE (lane adapters-thin, K4: the schema's tuple / list / csr container, which
// mojolearn_estimator_attribute_form answers MOJOLEARN_PRESENT_RESULT): ONE mojolearn_estimator_result read by the one
// nested reader (resultOutputs), as the core nested it: an Output whose Items are the tuple's / list's items in their
// stated types (Tuple set for a tuple; one per row), or whose Sparse is the CSR matrix; Absent for Python's None.
// (Deleted: attributeTuple / attributeRows / attributeTupleRows, listItemsOf, csrAttribute.)
func attributeNested(m *Model, name string) (Output, error) {
	if m == nil {
		return Output{}, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return Output{}, err
	}
	cn := keyCString(name)
	state := C.int64_t(m.state.Load())
	var result C.int64_t
	if err := m.do("estimator_result", func() C.int64_t {
		return C.mojolearn_estimator_result(state, cn, &result)
	}); err != nil {
		return Output{}, err
	}
	defer C.mojolearn_result_free(result)
	out, err := resultOutputs(result, nil)
	if err != nil {
		return Output{}, err
	}
	if len(out) == 1 {
		o := out[0]
		o.Name = name
		return o, nil
	}
	return Output{Name: name, Map: out}, nil
}

// attributeItems: one presented read (Model.Attribute) as Go's slice of T: the keys of a keyed state map (plan
// "keyed_states": causes_).
func attributeItems[T int64 | float64](m *Model, name string) ([]T, error) {
	a, err := m.Attribute(name)
	if err != nil {
		return nil, err
	}
	return vectorOf[T](a)
}

// attributeTexts: one presented text read as []string (the text keys of a keyed state map).
func attributeTexts(m *Model, name string) ([]string, error) {
	a, err := m.Attribute(name)
	if err != nil {
		return nil, err
	}
	return textsOf(a)
}

// dictOf is Python's dict(zip(keys, values)) (plan "keyed_states": CauseSpecificCoxFitter.fitters_ keyed by causes_;
// contract K4 "Kept"): a Go map of the two reads, which hold one value per key.
func dictOf[K comparable, V any](keys []K, values []V) (map[K]V, error) {
	if keys == nil && values == nil {
		return nil, nil
	}
	if len(keys) != len(values) {
		return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: a dict of %d keys and %d values", len(keys),
			len(values)))
	}
	out := make(map[K]V, len(keys))
	for i, k := range keys { // small-loop(the entries of one dict)
		out[k] = values[i]
	}
	return out, nil
}

// outputForm is one function output's form the adapter still applies this wave (generated): a container of its items
// (plan output "container_form": fold_sizes' rows, causal's band); round 2 (lane wiring-core's function output keys):
// boolean: a flag read as Go's bool (plan bool_outputs); stateRows: NEW states the core answers as int64 rows (family,
// handle) (state_family; lane thin3-g1, rows 16-17: its families output is a sizes output, it leaves); handleFamily /
// given: one handle of that family, the caller's own model when it is
// the one given as that param (handle_family / given_param). Lane adapters-thin (K3 (a), (b)): nested: an output the
// core answers nested in the RESULT (no dst; read whole, Output.Items / Map); sizes: the output another is cut by (no
// dst; the core leaves it: not offered).
type outputForm struct {
	name         string
	container    string
	items        []string
	rows         bool
	width        int
	boolean      bool
	stateRows    bool
	handle       bool
	handleFamily int64
	given        string
	nested       bool
	sizes        bool
}

// firstWord is an output's one number (its Scalar, or the first element of its array): a flag or a handle.
func firstWord(o Output) int64 {
	if o.Array != nil {
		if w := elementsOf[int64](o.Array); len(w) > 0 {
			return w[0]
		}
	}
	return int64(o.Scalar)
}

// answeredModel is a handle a function answers as a model (lane wiring-core, handle_family / given_param: check_cv's
// splitter, get_scorer's specification): nil for 0; the caller's own model when the handle is the one it gave as
// `given`; else a NEW model of the class the core names, which the caller owns.
func answeredModel(h, family int64, given string, keys []string, values []Value) (Estimator, error) {
	if h == 0 {
		return nil, nil
	}
	for i, k := range keys { // small-loop(the call's named values, a handful)
		if given != "" && k == given && values[i].model != nil && values[i].model.state.Load() == h {
			return typed(values[i].model), nil
		}
	}
	m, err := wrapClass(C.int64_t(family), C.int64_t(h))
	if err != nil {
		return nil, err
	}
	return typed(m), nil
}

// containerOf is an output presented in its container (the forms vectorOf / tupleOf / rowsOf / textsOf): Go's typed
// slice for one item type, []any for mixed items.
func containerOf(a Array, f outputForm) (any, error) {
	uniform := ""
	for i, t := range f.items {
		if i == 0 {
			uniform = t
		} else if t != uniform {
			uniform = "mixed"
		}
	}
	if _, ok := a.(Labels); ok {
		return textsOf(a)
	}
	switch {
	case f.rows && uniform == "int":
		return rowsOf[int64](a, f.width)
	case f.rows && (uniform == "float" || uniform == ""):
		return rowsOf[float64](a, f.width)
	case f.rows:
		return tupleRowsOf(a, f.items, f.width)
	case uniform == "int":
		return vectorOf[int64](a)
	case uniform == "float" || uniform == "":
		return vectorOf[float64](a)
	}
	return tupleOf(a, f.items)
}

// applyForms presents a function's outputs in their forms (once per call, after the outputs are read): a kept container
// in Output.Container; round 2: a flag as a bool in Container, state handles as Estimators in Container ([]Estimator
// with their families output, which then leaves; one Estimator for a handle_family output); a sizes output leaves (the
// core's). keys / values: the call's named values (a given_param's model).
func applyForms(out Outputs, forms []outputForm, keys []string, values []Value) (Outputs, error) {
	drop := map[string]bool{}
	for _, f := range forms { // small-loop(the function's output forms, a handful)
		if f.sizes {
			drop[f.name] = true
			continue
		}
		if f.nested {
			continue // read whole, as the core nested it
		}
		k := -1
		for i := range out {
			if out[i].Name == f.name {
				k = i
			}
		}
		if k < 0 || out[k].Absent {
			continue
		}
		switch {
		case f.boolean:
			out[k].Container = firstWord(out[k]) != 0
			continue
		case f.handle:
			m, err := answeredModel(firstWord(out[k]), f.handleFamily, f.given, keys, values)
			if err != nil {
				return nil, err
			}
			out[k].Container = m
			continue
		case f.stateRows:
			// (lane thin3-g1, rows 16-17: the core's int64 rows (family, handle), n x 2; deleted: the families
			// output's lookup and its short-list fallback)
			if out[k].Array == nil {
				continue
			}
			w, ok := out[k].Array.(*Matrix[int64])
			if !ok || len(w.Data)%2 != 0 {
				return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: the states of %s are not the core's "+
					"(family, handle) rows", f.name))
			}
			models := make([]Estimator, len(w.Data)/2)
			for i := range models { // small-loop(the call's fitted models, one per fold)
				fam, h := w.Data[2*i], w.Data[2*i+1]
				if h == 0 {
					continue // (a failed fit: nil)
				}
				m, err := wrapClass(C.int64_t(fam), C.int64_t(h))
				if err != nil {
					return nil, err
				}
				models[i] = typed(m)
			}
			out[k].Container = models
			continue
		}
		if out[k].Array == nil {
			continue
		}
		c, err := containerOf(out[k].Array, f)
		if err != nil {
			return nil, err
		}
		out[k].Container = c
	}
	if len(drop) == 0 {
		return out, nil
	}
	kept := out[:0]
	for _, o := range out {
		if !drop[o.Name] {
			kept = append(kept, o)
		}
	}
	return kept, nil
}

// ---- (2) explicit folds ---------------------------------------------------------------------------------------

// FoldPair is one explicit fold: the rows (0-based) the fold trains on and the rows it tests on.
type FoldPair struct {
	Train []int64
	Test  []int64
}

// FoldPairs is a cv given as explicit folds (scikit-learn's list of (train, test) index pairs; TargetEncoder's,
// cross_validate's, a search's cv) as ONE TREE (lane adapters-thin, rows 7, 8: a list of pairs, each a list of two
// lists of ints), the nested value any list is. The core recognises explicit folds in it, makes its splitter of them
// and checks them in scikit-learn's words. The rows are 0-based, as Go counts. (Deleted: THE FOLDS WORDS.)
func FoldPairs(pairs ...FoldPair) Value {
	side := func(rows []int64) Value {
		items := make([]Value, len(rows))
		for i, r := range rows { // small-loop(one side's rows, once per construction)
			items[i] = Int(r)
		}
		return ValueList(items...)
	}
	folds := make([]Value, len(pairs))
	for i, p := range pairs { // small-loop(the caller's folds)
		folds[i] = ValueList(side(p.Train), side(p.Test))
	}
	return ValueList(folds...)
}

// ---- (3) lent float32 -----------------------------------------------------------------------------------------

// valueF32Kind is a described float32 ARRAY value (MOJOLEARN_VALUE_ARRAY | MOJOLEARN_VALUE_STRIDED).
const valueF32Kind = C.MOJOLEARN_VALUE_ARRAY | C.MOJOLEARN_VALUE_STRIDED

// Float32Value is a float32 array parameter given as it is held (an NN block's state piece: Mamba's conv / ssm
// state, a Transformer's cache), DESCRIBED to the core over m.Data (MOJOLEARN_VALUE_STRIDED: no conversion here).
// Given to a constructor or SetParams it is LENT (ABI 15, the NN blocks' in-place state): the core keeps a view of
// m.Data where its member reads and writes the state in place, so the model pins m.Data for the state's life (as
// every lent value: Model.lent) and the caller keeps m alive and does not move or replace its Data meanwhile. A
// value of another call is read during that call only.
func Float32Value(m *Matrix[float32]) Value {
	if m == nil {
		return None()
	}
	return Value{kind: valueF32Kind, integer: int64(len(m.Data)), number: float64(m.Cols), f32: m.Data,
		f32Rows: m.Rows, f32Cols: m.Cols}
}

// f32Descriptor is the mojolearn_strided of a Float32Value (rank 2, row-major; a one-column matrix rank 1).
func (v Value) f32Descriptor() *C.mojolearn_strided {
	d := &C.mojolearn_strided{dtype: C.MOJOLEARN_DTYPE_F32, rank: 2, extent0: C.int64_t(v.f32Rows),
		extent1: C.int64_t(v.f32Cols), stride0: C.int64_t(4 * v.f32Cols), stride1: 4}
	if v.f32Cols == 1 {
		d.rank, d.extent1, d.stride0, d.stride1 = 1, 0, 4, 0
	}
	if len(v.f32) > 0 {
		d.data = unsafe.Pointer(unsafe.SliceData(v.f32))
	}
	return d
}

// lentAddr is the first element of the buffer a lent value borrows (the pin's target), or nil.
func (v Value) lentAddr() any {
	switch {
	case len(v.f32) > 0:
		return &v.f32[0]
	case len(v.tuple) > 0:
		return &v.tuple[0]
	case len(v.ints) > 0:
		return &v.ints[0]
	}
	return nil
}

// ---- (4) the ABI 15 reads -------------------------------------------------------------------------------------

// timesUnitNS is the mojolearn_strided unit word of nanoseconds (Go's time resolution).
const timesUnitNS = 10

// paramTimes is a DATETIMES parameter's elements as Go times (mojolearn_estimator_get_param_times, ABI 15: the
// core converts to nanoseconds since 1970; NaT stays math.MinInt64 nanoseconds). The caller holds m.mu.
func (m *Model) paramTimes(key string) ([]time.Time, error) {
	ckey := keyCString(key)
	state := C.int64_t(m.state.Load())
	var n C.int64_t
	if err := m.do("get_param_times", func() C.int64_t {
		return C.mojolearn_estimator_get_param_times(state, ckey, timesUnitNS, 1, 0, nil, 0, &n)
	}); err != nil {
		return nil, err
	}
	ticks := make([]C.int64_t, int(n))
	if n > 0 {
		if err := m.do("get_param_times", func() C.int64_t {
			return C.mojolearn_estimator_get_param_times(state, ckey, timesUnitNS, 1, 0, &ticks[0], n, &n)
		}); err != nil {
			return nil, err
		}
	}
	out := make([]time.Time, len(ticks))
	for i, t := range ticks { // small-loop(the parameter's datetimes, once per Param read)
		out[i] = time.Unix(0, int64(t)).UTC()
	}
	return out, nil
}

// ---- (5) the record sent as its parts -------------------------------------------------------------------------

// Record is a value of named arrays given where a function takes an argument as its parts (the manifest's
// "part_of": the chem fingerprints take read_smiles' molecules record): each part is sent under its name and the
// whole is absent. RecordOf makes one of a function's Outputs.
type Record map[string]Array

// RecordOf is a function's outputs as a Record (read_smiles' result given to morgan_fingerprint), each output's
// array under its name.
func RecordOf(o Outputs) Record {
	r := make(Record, len(o))
	for _, x := range o {
		if x.Name != "" && !x.Absent && x.Array != nil {
			r[x.Name] = x.Array
		}
	}
	return r
}

// wholeOf is an argument that may be given as its parts: the Array itself, or nil for a Record (or nil); any other
// value is refused in words.
func wholeOf(v any, name string) (Array, error) {
	switch w := v.(type) {
	case nil:
		return nil, nil
	case Record:
		return nil, nil
	case Outputs:
		return nil, nil
	case Array:
		return w, nil
	}
	return nil, newError("TypeError", fmt.Sprintf("mojolearn: %s is an Array or a Record of its parts, not %T", name, v))
}

// partOf is the part `name` of an argument given as a Record (or Outputs), else nil (not sent).
func partOf(v any, name string) Array {
	switch r := v.(type) {
	case Record:
		return r[name]
	case Outputs:
		if x, ok := r.Get(name); ok && !x.Absent {
			return x.Array
		}
	}
	return nil
}
