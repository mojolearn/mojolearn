// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// THE WAVE-4 FORMS (hand-written, generic; lane forms-a, 2026-12-08; lane adapters-thin, 2026-12-09: the containers of
// ATTRIBUTES, the split and list function outputs, the folds layout and the digest encoder are the CORE's now, read
// with the one nested reader: runtime.go resultOutputs / attributeNested):
//   - A STATE map keyed by another read (keyedStates, plan "keyed_states"), one core answer. (Every
//     method and function output container is the core's now, nested: thin5-core D3, thin6-core M1.)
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
	"slices"
	"strings"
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
	case *BoolMatrix:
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

// (Deleted, lane thin6-g1 after thin6-core M1: itemOf, tupleOf, rowWidth, rowsOf and tupleRowsOf, a FUNCTION output's
// container the adapter presented (causal's band, model_selection's fold_sizes, butina's members, npde_tests): the
// core nests those outputs in the RESULT now, read by the one nested reader.)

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

// attributeTexts: one presented text read as []string (a text attribute of rank 1).
func attributeTexts(m *Model, name string) ([]string, error) {
	a, err := m.Attribute(name)
	if err != nil {
		return nil, err
	}
	return textsOf(a)
}

// ---- lane go-api: the typed reads of the attributes Go did not offer (text, BOOL, ESTIMATOR) --------------------------
// Each is ONE presented read (Model.Attribute: the core's form, copied once) given its Go type; nothing is converted
// but the one value's type.

// attributeText is a text attribute of rank 0 (a mode word, a name, a digest) as Go's string ("" for Python's None).
func attributeText(m *Model, name string) (string, error) {
	a, err := m.Attribute(name)
	if err != nil || a == nil {
		return "", err
	}
	switch v := a.(type) {
	case Labels:
		if len(v) <= 1 {
			return strings.Join(v, ""), nil
		}
	case TextValue:
		return string(v), nil
	}
	return "", newError("TypeError", fmt.Sprintf("mojolearn: %s's attribute %s is not one text", m.EstimatorName(), name))
}

// attributeJSON is a text attribute holding a JSON document (the schema's "text": "json") as Go's raw JSON.
func attributeJSON(m *Model, name string) (JSON, error) {
	s, err := attributeText(m, name)
	return JSON(s), err
}

// attributeBools is a BOOL attribute (the schema's "as": "BOOL") as its presented *BoolMatrix (nil for Python's None).
func attributeBools(m *Model, name string) (*BoolMatrix, error) {
	a, err := m.Attribute(name)
	if err != nil || a == nil {
		return nil, err
	}
	if b, ok := a.(*BoolMatrix); ok {
		return b, nil
	}
	return nil, newError("TypeError", fmt.Sprintf("mojolearn: %s's attribute %s is not a bool", m.EstimatorName(), name))
}

// attributeBool is a BOOL attribute of rank 0 as Go's bool.
func attributeBool(m *Model, name string) (bool, error) {
	b, err := attributeBools(m, name)
	if err != nil || b == nil {
		return false, err
	}
	if len(b.Data) != 1 {
		return false, newError("TypeError", fmt.Sprintf("mojolearn: %s's attribute %s holds %d bools, not one",
			m.EstimatorName(), name, len(b.Data)))
	}
	return b.Data[0], nil
}

// attributeOptionalBool is a BOOL attribute of rank 0 that may be Python's None (the schema's "none_negative"): nil
// for None, else the bool.
func attributeOptionalBool(m *Model, name string) (*bool, error) {
	b, err := attributeBools(m, name)
	if err != nil || b == nil {
		return nil, err
	}
	if len(b.Data) != 1 {
		return nil, newError("TypeError", fmt.Sprintf("mojolearn: %s's attribute %s holds %d bools, not one",
			m.EstimatorName(), name, len(b.Data)))
	}
	v := b.Data[0]
	return &v, nil
}

// attributeBoolVector is a BOOL attribute of rank 1 as Go's []bool (the presented matrix's own slice, no copy).
func attributeBoolVector(m *Model, name string) ([]bool, error) {
	b, err := attributeBools(m, name)
	if err != nil || b == nil {
		return nil, err
	}
	return b.Data, nil
}

// attributeEstimator is an ESTIMATOR attribute (an optimizer's lr_schedule, a decode session's state): the model it
// holds as a NEW model of its generated type that the caller owns and releases (TypedEstimators), nil for Python's
// None (one presented-form read first: a None attribute has no RESULT to read).
func attributeEstimator(m *Model, name string) (Estimator, error) {
	none, err := m.attributeIsNone(name)
	if err != nil || none {
		return nil, err
	}
	es, err := m.TypedEstimators(name)
	if err != nil {
		return nil, err
	}
	if len(es) == 1 {
		return es[0], nil
	}
	for _, e := range es { // (the models made are released: none leaks)
		_ = e.base().Release()
	}
	if len(es) == 0 {
		return nil, nil
	}
	return nil, newError("TypeError", fmt.Sprintf("mojolearn: %s's attribute %s holds %d estimators, not one",
		m.EstimatorName(), name, len(es)))
}

// keyedStates is A STATE MAP KEYED BY ANOTHER ATTRIBUTE as the core answers it (lane adopt-go-cpp, core-forms B1:
// plan "keyed_states", CauseSpecificCoxFitter.fitters_ keyed by causes_): ONE mojolearn_estimator_present
// (Model.Present: the NAMED_STATES form, the new states and their keys, numbers as the core answers them in "@keys", else
// the texts of the field "@names" names; lane w712, deleted: the parsing of a number's text here), Python's dict with
// each value a new model the caller owns and releases. (Was: the keys attribute read, the states read and
// dictOf's pairing, three reads, in the generated accessor.)
func keyedStates[K int64 | float64 | string](m *Model, name string) (map[K]Estimator, error) {
	out, err := m.Present(name)
	if err != nil {
		return nil, err
	}
	release := func() {
		for _, o := range out {
			if states, ok := o.Container.([]Estimator); ok {
				for _, s := range states {
					if s != nil {
						_ = s.base().Release()
					}
				}
			}
		}
	}
	held, _ := out.Get(name)
	states, _ := held.Container.([]Estimator)
	var keys []K
	ok := true
	for _, o := range out { // small-loop(the answer's few fields: the states and their keys)
		switch v := o.Array.(type) {
		case Labels:
			keys, ok = keysAs[K]([]string(v))
		case TextValue:
			keys, ok = keysAs[K]([]string{string(v)})
		case *Matrix[int64]:
			keys, ok = keysAs[K](v.Data)
		case *Matrix[float64]:
			keys, ok = keysAs[K](v.Data)
		}
	}
	if held.Absent && states == nil {
		return nil, nil // (Python's None)
	}
	if !ok {
		release()
		return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: %s's attribute %s answered keys that are not %Ts",
			m.EstimatorName(), name, *new(K)))
	}
	if len(keys) != len(states) {
		release()
		return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: %s's attribute %s answered %d states and %d keys",
			m.EstimatorName(), name, len(states), len(keys)))
	}
	dict := make(map[K]Estimator, len(keys))
	for i, key := range keys { // small-loop(the dict's entries)
		dict[key] = states[i]
	}
	return dict, nil
}

// keysAs is a keyed answer's keys as the map's key type: as answered, or whole float64 keys, which the core answers as
// int64, back as float64; false for any other pair of types.
func keysAs[K int64 | float64 | string, V int64 | float64 | string](values []V) ([]K, bool) {
	keys := make([]K, len(values))
	for i, v := range values { // small-loop(the dict's keys)
		key, ok := any(v).(K)
		if whole, isInt := any(v).(int64); !ok && isInt {
			key, ok = any(float64(whole)).(K)
		}
		if !ok {
			return nil, false
		}
		keys[i] = key
	}
	return keys, true
}

// resultMatrix is a field of a fit's result object as the struct's Matrix type (lane adopt-go-cpp, core-forms B2: STL.fit's
// DecomposeResult, answered in the fit's RESULT and read once by callDynamic; was one accessor read per field after the
// fit): the field's array as the core answered it, nil for an absent or None field; another type is refused in words
// (outputAs). No core call.
func resultMatrix[T Number](answer Outputs, name string) (*Matrix[T], error) {
	o, ok := answer.Get(name)
	if !ok || o.Absent || o.Array == nil {
		return nil, nil
	}
	return outputAs[T](o.Array, name)
}

// resultVector is resultMatrix's elements, for a struct field of a slice type (a rank-1 field): the array's own
// slice, no copy; nil for an absent or None field.
func resultVector[T Number](answer Outputs, name string) ([]T, error) {
	m, err := resultMatrix[T](answer, name)
	if err != nil || m == nil {
		return nil, err
	}
	return m.Data, nil
}

// outputForm is one function output's form (generated): stateRows: NEW states the core answers as int64 rows (family,
// handle) (state_family; lane thin3-g1, rows 16-17: its families output is a sizes output, it leaves); handleFamily /
// given: one handle of that family, the caller's own model when it is the one given as that param (handle_family /
// given_param). Lane adapters-thin (K3 (a), (b)): nested: an output the core answers nested in the RESULT (no dst;
// read whole, Output.Items / Map: a split or list output and, thin6-core M1, a container one); sizes: the output
// another is cut by (no dst; the core leaves it: not offered). (Deleted, lane thin6-g1: container / items / rows /
// width, the adapter's container of a function output, thin6-core M1; boolean, a flag by the manifest's bool_outputs:
// the core answers its dtype MOJOLEARN_DTYPE_BOOL, thin6-core M3, read in function.call.)
type outputForm struct {
	name         string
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
// splitter, get_scorer's specification): nil for 0; the caller's own model when the core says the handle is the one
// given as parameter `given` (lane adopt-go-cpp, core-forms R17: the RESULT's "@given.<output>", the parameter's name;
// deleted: this runtime's compare of the handle with each given model's state); else a NEW model of the class the core
// names, which the caller owns.
func answeredModel(h, family int64, given string, keys []string, values []Value) (Estimator, error) {
	if h == 0 {
		return nil, nil
	}
	for i, k := range keys { // small-loop(the call's named values, a handful)
		if given != "" && k == given && values[i].model != nil {
			return typed(values[i].model), nil
		}
	}
	m, err := wrapClass(C.int64_t(family), C.int64_t(h))
	if err != nil {
		return nil, err
	}
	return typed(m), nil
}

// applyForms presents a function's outputs in their forms (once per call, after the outputs are read): state handles
// as Estimators in Container ([]Estimator with their families output, which then leaves; one Estimator for a
// handle_family output); a sizes output leaves (the core's). keys / values: the call's named values (a given_param's
// model); given: output name -> the parameter whose handle it is, as the core marks it (the RESULT's
// "@given.<output>", core-forms R17; nil: none).
func applyForms(out Outputs, forms []outputForm, keys []string, values []Value,
	given map[string]string) (Outputs, error) {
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
		case f.handle:
			m, err := answeredModel(firstWord(out[k]), f.handleFamily, given[f.name], keys, values)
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
			w, ok := int64Words(out[k].Array)
			if !ok || len(w)%2 != 0 {
				return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: the states of %s are not the core's "+
					"(family, handle) rows", f.name))
			}
			models := make([]Estimator, len(w)/2)
			for i := range models { // small-loop(the call's fitted models, one per fold)
				fam, h := w[2*i], w[2*i+1]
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
	var data unsafe.Pointer
	if len(v.f32) > 0 {
		data = unsafe.Pointer(unsafe.SliceData(v.f32))
	}
	if v.f32Cols == 1 {
		return describe(data, C.MOJOLEARN_DTYPE_F32, 0, int64(v.f32Rows))
	}
	return describe(data, C.MOJOLEARN_DTYPE_F32, 0, int64(v.f32Rows), int64(v.f32Cols))
}

// valueShapedIntsKind is a described INTEGERS value of any shape (MOJOLEARN_VALUE_INTEGERS | MOJOLEARN_VALUE_STRIDED;
// lane w560-array-params: ArrayOf of an integer element type). ArrayOf of a float element type is valueF32Kind's word
// (ARRAY | STRIDED) with its shape set.
const valueShapedIntsKind = C.MOJOLEARN_VALUE_INTEGERS | C.MOJOLEARN_VALUE_STRIDED

// ArrayOf is an array parameter of ANY shape (rank 1 .. 8) and element type, as the caller holds it: data its elements
// in C (row-major) order, shape its extents (their product is len(data)). It is DESCRIBED to the core over data (no
// copy, no conversion here; data is pinned for the call), so the parameter receives its true shape and element type:
// a parameter that reads them takes any rank (RandomStream's array parameters broadcast as NumPy's; choice answers in
// a's own element type), any other refuses a rank above 2 in its words. Read during the call that takes it.
func ArrayOf[T float32 | float64 | int8 | uint8 | int16 | uint16 | int32 | uint32 | int64 | uint64](data []T,
	shape ...int64) Value {
	var dtype int64
	ints := true
	switch any(data).(type) {
	case []float32:
		dtype, ints = C.MOJOLEARN_DTYPE_F32, false
	case []float64:
		dtype, ints = C.MOJOLEARN_DTYPE_F64, false
	case []int8:
		dtype = C.MOJOLEARN_DTYPE_I8
	case []uint8:
		dtype = C.MOJOLEARN_DTYPE_U8
	case []int16:
		dtype = C.MOJOLEARN_DTYPE_I16
	case []uint16:
		dtype = C.MOJOLEARN_DTYPE_U16
	case []int32:
		dtype = C.MOJOLEARN_DTYPE_I32
	case []uint32:
		dtype = C.MOJOLEARN_DTYPE_U32
	case []int64:
		dtype = C.MOJOLEARN_DTYPE_I64
	default:
		dtype = C.MOJOLEARN_DTYPE_U64
	}
	kind := int64(valueF32Kind)
	if ints {
		kind = valueShapedIntsKind
	}
	v := Value{kind: kind, integer: int64(len(data)), shape: append([]int64{}, shape...), shapedDtype: dtype}
	if len(data) > 0 {
		v.shaped = unsafe.Pointer(unsafe.SliceData(data))
	}
	return v
}

// arrayItem is array k of a call's block among a nested value's items (a MOJOLEARN_TREE_ARRAY node).
func arrayItem(k int) Value { return treeLeaf(C.MOJOLEARN_TREE_ARRAY, "", int64(k)) }

// heldElements is an array a Value holds, given in an array block: its first element, extents and element type.
type heldElements struct {
	data    unsafe.Pointer
	extents []int64
	dtype   int64
}

func (h heldElements) DType() DType { return DType(h.dtype) }

func (h heldElements) Shape() []int {
	shape := make([]int, len(h.extents))
	for k, n := range h.extents { // small-loop(the axes)
		shape[k] = int(n)
	}
	return shape
}

func (h heldElements) view() (arrayView, error) {
	v := arrayView{ptr: h.data, dtype: h.dtype, tensor: true, rows: 1, cols: 1, matrix: len(h.extents) == 2}
	for k, n := range h.extents { // small-loop(the axes)
		v.extents = append(v.extents, C.int64_t(n))
		if k == 0 {
			v.rows = n
		} else {
			v.cols *= n
		}
	}
	return v, nil
}

// sessionValue is a value of a call in a session as a node of its arguments: an array it holds an entry of the call's
// block, a list of texts, of tensors or of estimators the list it is; any other as it is.
func sessionValue(v Value, block *[]Array) Value {
	extents := func(cols int64) []int64 {
		if cols > 0 {
			return []int64{v.integer / cols, cols}
		}
		return []int64{v.integer}
	}
	held := func(data unsafe.Pointer, shape []int64, dtype int64) Value {
		*block = append(*block, heldElements{data, shape, dtype})
		return arrayItem(len(*block) - 1)
	}
	switch v.kind {
	case C.MOJOLEARN_VALUE_ARRAY, valueUntypedNumbers:
		return held(unsafe.Pointer(unsafe.SliceData(v.tuple)), extents(int64(v.number)), C.MOJOLEARN_DTYPE_F64)
	case C.MOJOLEARN_VALUE_INTEGERS:
		return held(unsafe.Pointer(unsafe.SliceData(v.ints)), extents(int64(v.number)), C.MOJOLEARN_DTYPE_I64)
	case C.MOJOLEARN_VALUE_DATETIMES:
		return held(unsafe.Pointer(unsafe.SliceData(v.ints)), extents(int64(v.number)), C.MOJOLEARN_DTYPE_DATETIME_NS)
	case valueShapedIntsKind, valueF32Kind:
		if v.shape != nil {
			return held(v.shaped, v.shape, v.shapedDtype)
		}
		return held(unsafe.Pointer(unsafe.SliceData(v.f32)), extents(int64(v.number)), C.MOJOLEARN_DTYPE_F32)
	case C.MOJOLEARN_VALUE_TEXT_COLUMN:
		list := make([]Value, len(v.texts))
		for k, s := range v.texts { // small-loop(one setting's texts)
			list[k] = Str(s)
		}
		return ValueList(list...)
	case C.MOJOLEARN_VALUE_TENSORS:
		list := make([]Value, len(v.ints))
		for k, id := range v.ints { // small-loop(the tensors)
			list[k] = tensorValue(id)
		}
		return ValueList(list...)
	case C.MOJOLEARN_VALUE_ESTIMATOR:
		if v.model != nil && v.model.tensorOf != nil { // (an estimator of the session: the tensor it is)
			return v.model.tensorOf.Value()
		}
	case C.MOJOLEARN_VALUE_ESTIMATOR_LIST:
		list := make([]Value, len(v.items))
		for k, x := range v.items { // small-loop(the estimators)
			switch {
			case x.model != nil:
				list[k] = sessionValue(Value{kind: C.MOJOLEARN_VALUE_ESTIMATOR, model: x.model}, block)
			case x.word == C.MOJOLEARN_HANDLE_DROP:
				list[k] = Str("drop")
			default:
				list[k] = Str("passthrough")
			}
			if x.named {
				list[k] = ValueTuple(Str(x.name), list[k])
			}
		}
		return ValueList(list...)
	case treeListKind, treeTupleKind, treeDictKind:
		list := make([]Value, len(v.list))
		for k, x := range v.list { // small-loop(one nested value's items)
			list[k] = sessionValue(x, block)
		}
		v.list = list
	}
	return v
}

// shapedDescriptor is the mojolearn_strided of an ArrayOf value (dense, C order, its own element type).
func (v Value) shapedDescriptor() *C.mojolearn_strided {
	return describe(v.shaped, v.shapedDtype, 0, v.shape...)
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

// numberArray is a number where a function takes an array that may be one number (an orbit's mu): an array of rank 0; in a
// Session's call the number it is (sessionArray).
type numberArray struct {
	Array
	value Value
}

// callNumbers is the call of a function some of whose options the core takes among the arrays (f.numbers): an option's
// number as an array of rank 0, its array (withArray) as itself, None or a nil array as one not given.
func (f *function) callNumbers(arrays []fnArray, opts []Option) (Outputs, error) {
	opts, err := paramOptions(nil, opts) // (a Set value by its Go type)
	if err != nil {
		return nil, err
	}
	left := make([]Option, 0, len(opts))
	for _, o := range opts { // small-loop(one call's options)
		if o.dstOf != "" || !slices.Contains(f.numbers, o.key) {
			left = append(left, o)
			continue
		}
		given := o.dst
		if given == nil {
			switch o.value.kind {
			case C.MOJOLEARN_VALUE_NONE:
				continue
			case C.MOJOLEARN_VALUE_FLOAT:
				given = numberArray{&Tensor[float64]{Extents: []int{}, Data: []float64{o.value.number}}, o.value}
			case C.MOJOLEARN_VALUE_INT:
				given = numberArray{&Tensor[int64]{Extents: []int{}, Data: []int64{o.value.integer}}, o.value}
			default: // (no number and no array: the core refuses it in its words)
				left = append(left, o)
				continue
			}
		}
		arrays = append(arrays, fnArray{o.key, given, rankAsGiven})
	}
	return f.call(arrays, left)
}

// withArray is the option that gives the array a in the place of the number that key takes (a nil a: not given).
func withArray(key string, a Array) Option { return Option{key: key, value: None(), dst: a} }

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
