// SPDX-License-Identifier: Apache-2.0

// THE WAVE-4 FORMS (hand-written, generic; lane forms-a, 2026-12-08). Each form is decided ONCE in the plan layer
// (tools/ops/adapter_templates/plan.py) and only rendered here, from the same plan entries the Python, Julia and R
// runtimes read:
//   - CONTAINERS (plan.container_of): a read the core answers as an array, presented in Go's natural container: a
//     slice of the stated item type ([]int64, []float64, []string; a tuple of mixed items []any), one slice per row
//     ([][]T), a map keyed by another read (dictOf), a CSR record (csrAttribute), a flat output cut into per-item
//     arrays by its lengths output (splitBy). Element by element in the stated type: nothing computed.
//   - FOLD_PAIRS (MOJOLEARN_VALUE_FOLD_PAIRS 17, ABI 15): explicit (train, test) folds given as `cv`, laid out as the
//     header's folds words.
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
// else the read's columns, a vector's items in pairs (model_selection's fold_sizes, n_train and n_test per fold, as
// Python's reshape(-1, 2)).
func rowWidth(a Array, width int) int {
	if width > 0 {
		return width
	}
	if s := a.Shape(); len(s) == 2 && s[0] > 1 && s[1] > 1 {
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

// The generated accessors of container attributes: one presented read (Model.Attribute), then its container.

func attributeItems[T int64 | float64](m *Model, name string) ([]T, error) {
	a, err := m.Attribute(name)
	if err != nil {
		return nil, err
	}
	return vectorOf[T](a)
}

func attributeTexts(m *Model, name string) ([]string, error) {
	a, err := m.Attribute(name)
	if err != nil {
		return nil, err
	}
	return textsOf(a)
}

func attributeTuple(m *Model, name string, items []string) ([]any, error) {
	a, err := m.Attribute(name)
	if err != nil {
		return nil, err
	}
	return tupleOf(a, items)
}

func attributeRows[T int64 | float64](m *Model, name string, width int) ([][]T, error) {
	a, err := m.Attribute(name)
	if err != nil {
		return nil, err
	}
	return rowsOf[T](a, width)
}

func attributeTupleRows(m *Model, name string, items []string, width int) ([][]any, error) {
	a, err := m.Attribute(name)
	if err != nil {
		return nil, err
	}
	return tupleRowsOf(a, items, width)
}

// dictOf is Python's dict(zip(keys, values)) (plan "dict", "keys_from": CauseSpecificCoxFitter.fitters_ keyed by
// causes_): a Go map of the two reads, which hold one value per key.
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

// listItemsOf reads every item of a LIST attribute (MOJOLEARN_PRESENT_LIST) as a slice of T, the core converting
// each once (dst dtype T).
func listItemsOf[T int64 | float64](m *Model, name string) ([][]T, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	cn := keyCString(name)
	state := C.int64_t(m.state.Load())
	var form [6]C.int64_t
	if err := m.do("attribute_form", func() C.int64_t {
		return C.mojolearn_estimator_attribute_form(m.cname, state, cn, &form[0])
	}); err != nil {
		return nil, err
	}
	if form[0] == C.MOJOLEARN_PRESENT_NONE {
		return nil, nil
	}
	var items C.int64_t
	if err := m.do("attribute_items", func() C.int64_t {
		return C.mojolearn_estimator_attribute_items(m.cname, state, cn, &items)
	}); err != nil {
		return nil, err
	}
	want := dtypeOf[T]()
	out := make([][]T, int(items))
	// driver-loop: over the attribute's items (three for a CSR record, once per read)
	for i := C.int64_t(0); i < items; i++ {
		var rows, cols, dt C.int64_t
		if err := m.do("attribute_item", func() C.int64_t {
			return C.mojolearn_estimator_attribute_item(m.cname, state, cn, i, nil, 0, -1, &rows, &cols, &dt)
		}); err != nil {
			return nil, err
		}
		cell := make([]T, int(rows*cols))
		if len(cell) == 0 || dt == C.MOJOLEARN_DTYPE_NONE {
			out[i] = cell
			continue
		}
		ptr := unsafe.Pointer(unsafe.SliceData(cell))
		bytes := C.int64_t(int64(len(cell)) * elemSize(int64(want)))
		if err := m.do("attribute_item", func() C.int64_t {
			return C.mojolearn_estimator_attribute_item(m.cname, state, cn, i, ptr, bytes, C.int64_t(want), &rows,
				&cols, &dt)
		}); err != nil {
			return nil, err
		}
		out[i] = cell
	}
	return out, nil
}

// csrAttribute is a fitted graph presented as a *CSR (plan "csr": the core's (indptr, indices, data) list; the shape
// read from the named attributes, "rows" the row count indptr gives; PAGA's connectivities_, PhenoGraph's graph_).
// None: nil.
func csrAttribute(m *Model, name string, shape [2]string) (*CSR, error) {
	// one read of the three items as float64 (the row pointers and columns are counts, exact in float64)
	reals, err := listItemsOf[float64](m, name)
	if err != nil || reals == nil {
		return nil, err
	}
	if len(reals) != 3 {
		return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: %s's %s is a list of %d items, not (indptr, "+
			"indices, data)", m.EstimatorName(), name, len(reals)))
	}
	s := &CSR{Indptr: convertAll[int64](reals[0]), Indices: convertAll[int64](reals[1]), Data: reals[2]}
	dims := [2]int{}
	for k, src := range shape {
		if src == "rows" || src == "" {
			dims[k] = len(s.Indptr) - 1
			continue
		}
		n, err := attributeScalar[int64](m, src)
		if err != nil {
			return nil, err
		}
		dims[k] = int(n)
	}
	s.Rows, s.Cols = dims[0], dims[1]
	return s, nil
}

// outputForm is one function output's presented form (generated from plan.container_of): a container of its items,
// or ("by") cut into per-item arrays by the lengths output named so (less `minus` each), which then leaves the
// outputs.
type outputForm struct {
	name      string
	container string
	items     []string
	rows      bool
	width     int
	by        string
	minus     int
	// round 2 (lane wiring-core's function output keys): ends 1: `by` holds each item's END (split_ends), 2: a leading
	// 0 then each END (CSR offsets); boolean: a flag read as Go's bool (plan bool_outputs); family: the output of the
	// member family of each state handle this output holds (state_family); handleFamily / given: one handle of that
	// family, the caller's own model when it is the one given as that param (handle_family / given_param)
	ends         int
	boolean      bool
	family       string
	handle       bool
	handleFamily int64
	given        string
}

// cutMatrix is m's elements cut into consecutive vectors (views of m's data, no copy): by lengths (less minus), or
// (ends) at each item's end, the next item starting where the last ended.
func cutMatrix[T Number](m *Matrix[T], marks []int64, minus int, ends bool) ([]Array, error) {
	out := make([]Array, 0, len(marks))
	at := 0
	for _, n := range marks { // small-loop(the items of one split output)
		stop := at + int(n) - minus
		if ends {
			stop = int(n)
		}
		if stop < at || stop > len(m.Data) {
			return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: an output of %d elements cut by %v",
				len(m.Data), marks))
		}
		out = append(out, &Matrix[T]{Rows: stop - at, Cols: 1, Data: m.Data[at:stop:stop]})
		at = stop
	}
	return out, nil
}

// splitBy is a flat output cut into a list of per-item arrays by its lengths output (plan "split_by": scorecard's
// splits / categories, CSI's edges with "split_minus" 1), or by its ends (ends 1; 2: CSR offsets, the leading 0
// skipped). Views, no copy.
func splitBy(flat, lengths Array, minus, ends int) ([]Array, error) {
	ns := elementsOf[int64](lengths)
	if ends == 2 && len(ns) > 0 {
		ns = ns[1:]
	}
	switch v := flat.(type) {
	case *Matrix[float32]:
		return cutMatrix(v, ns, minus, ends > 0)
	case *Matrix[float64]:
		return cutMatrix(v, ns, minus, ends > 0)
	case *Matrix[int32]:
		return cutMatrix(v, ns, minus, ends > 0)
	case *Matrix[int64]:
		return cutMatrix(v, ns, minus, ends > 0)
	case nil:
		return nil, nil
	}
	return nil, newError("TypeError", fmt.Sprintf("mojolearn: an output of dtype %d cannot be split", flat.DType()))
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

// applyForms presents a function's outputs in their forms (once per call, after the outputs are read): a container
// in Output.Container, a split in Output.Parts (its lengths output then leaves the outputs); round 2: a flag as a bool
// in Container, state handles as Estimators in Container ([]Estimator with their families output, which then leaves;
// one Estimator for a handle_family output). keys / values: the call's named values (a given_param's model).
func applyForms(out Outputs, forms []outputForm, keys []string, values []Value) (Outputs, error) {
	drop := map[string]bool{}
	for _, f := range forms { // small-loop(the function's output forms, a handful)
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
		case f.family != "":
			fams, ok := out.Get(f.family)
			drop[f.family] = true
			if !ok || out[k].Array == nil || fams.Array == nil {
				continue
			}
			hs, fs := elementsOf[int64](out[k].Array), elementsOf[int64](fams.Array)
			models := make([]Estimator, len(hs))
			for i, h := range hs { // small-loop(the call's fitted models, one per fold)
				if h == 0 || i >= len(fs) {
					continue // (a failed fit: nil)
				}
				m, err := wrapClass(C.int64_t(fs[i]), C.int64_t(h))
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
		if f.by != "" {
			lengths, ok := out.Get(f.by)
			if !ok || lengths.Array == nil {
				continue
			}
			parts, err := splitBy(out[k].Array, lengths.Array, f.minus, f.ends)
			if err != nil {
				return nil, err
			}
			out[k].Parts = parts
			drop[f.by] = true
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
// cross_validate's, a search's cv): MOJOLEARN_VALUE_FOLD_PAIRS (ABI 15), THE FOLDS WORDS [P, the P train counts, the P
// test counts, every train side, every test side] built once here. The core makes its splitter of them (a function
// call's for the call, a construction's for the model) and checks them in scikit-learn's words. The rows are 0-based,
// as Go counts, so MOJOLEARN_VALUE_BASE1 (512: a 1-based language's rows) is never set here.
func FoldPairs(pairs ...FoldPair) Value {
	total := 1 + 2*len(pairs)
	for _, p := range pairs {
		total += len(p.Train) + len(p.Test)
	}
	words := make([]int64, 0, total)
	words = append(words, int64(len(pairs)))
	for _, p := range pairs {
		words = append(words, int64(len(p.Train)))
	}
	for _, p := range pairs {
		words = append(words, int64(len(p.Test)))
	}
	for _, p := range pairs {
		words = append(words, p.Train...)
	}
	for _, p := range pairs {
		words = append(words, p.Test...)
	}
	return Value{kind: C.MOJOLEARN_VALUE_FOLD_PAIRS, integer: int64(len(words)), ints: words}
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
