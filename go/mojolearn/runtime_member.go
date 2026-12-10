// SPDX-License-Identifier: Apache-2.0

// THE DYNAMIC FORM (hand-written, generic; lane mrun-g1, 2026-12-09): any estimator made by its Python class name and
// any of its methods called by its Python name, as the C++ adapter's mojolearn::Estimator and the Rust adapter's
// Estimator::new / call do. The generated types call the same runtime (newModel, Model.fit, mojolearn_member_call_named);
// this form adds no route of its own: the core answers the method's op, fit output and query (mojolearn_estimator_method),
// a plain fit or a partial fit is Model.fit, every other call is ONE mojolearn_member_call_named with the call's keyword
// arrays in its ARRAY BLOCK (KeywordArrays, as a fit's), no dst and a RESULT, read once by the one nested reader
// (resultOutputs) and freed. The conformance runner's member cases (member_cases_test.go) replay through it.
//
// Cost (Care): once per call, the method's words asked of the core by name (a dynamic call has no generated data to
// hold them); nothing per row; the arrays borrowed for the call (pinned, no copy).

package mojolearn

/*
#include <stdlib.h>
#include "mojolearn_core.h"
*/
import "C"

import (
	"math"
	"runtime"
	"unsafe"
)

// arrayBlock is a call's ARRAY BLOCK (mojolearn_member_call_named's n_arrays, array_keys, arrays, array_ranks,
// array_shapes, array_dtypes): the keyword arrays of the call's options, each by pointer in its own dtype.
type arrayBlock struct {
	keys   []*C.char // interned names (keyCString): nothing to free
	ptrs   []unsafe.Pointer
	ranks  []C.int64_t
	dtypes []C.int64_t
	shapes []*C.int64_t
}

// blockOf is the array block of the options' KeywordArrays (a tuple's items in order, an absent one left out), every
// buffer pinned on pin for the call (lane wire-gen2's fitArrays block, shared by the dynamic call).
func blockOf(opts []CallOption, pin *runtime.Pinner) (arrayBlock, error) {
	var b arrayBlock
	// driver-loop: over the keyword arrays the caller gave (a few)
	for _, o := range opts {
		if !o.isA {
			continue
		}
		for _, a := range o.arrays {
			v, err := viewOf(a)
			if err != nil {
				return b, err
			}
			if v.absent {
				continue
			}
			pinViews(pin, v)
			ext := v.extents
			if len(ext) == 0 {
				ext = []C.int64_t{C.int64_t(v.rows), C.int64_t(v.cols)}
				// (lane forms-c: a *Table, eval_set's X, is rank 2 rows x cols whatever its width, its dtype word
				// MOJOLEARN_X_TABLE: capi/mojolearn_core.h "A TABLE X"; a rank-3 or higher array is a Tensor, whose
				// extents are its own; lane last-g1: a Matrix, one column included, is rank 2 as the caller's Array
				// states it (`matrix`), never guessed from its width: an n x 1 Matrix went as a vector)
				if v.cols <= 1 && !v.matrix && v.dtype != C.MOJOLEARN_X_TABLE {
					ext = ext[:1]
				}
			}
			if v.ptr != nil {
				pin.Pin(v.ptr)
			}
			pin.Pin(&ext[0])
			b.keys = append(b.keys, keyCString(o.key))
			b.ptrs = append(b.ptrs, v.ptr)
			b.ranks = append(b.ranks, C.int64_t(len(ext)))
			b.dtypes = append(b.dtypes, C.int64_t(v.dtype))
			b.shapes = append(b.shapes, &ext[0])
		}
	}
	return b, nil
}

// NewModel makes any estimator by its Python class name, its parameters given as With(name, value) options (the
// dynamic form of the generated New<Name> functions: the same one construction, checked by the core in the Python
// constructor's words).
func NewModel(name string, opts ...Option) (*Model, error) {
	return newModel(name, opts)
}

// CallMethod calls the method named method (its Python name) of any model: X, y (nil: not given) and the options as a
// generated method takes them (Keyword / Arg values, KeywordArrays for the arrays the method takes by name,
// SampleWeight). A plain fit or a partial fit answers no outputs; every other call answers the outputs the core keeps
// for it, by name, and the call's number (a score, a scalar method's answer; NaN when it gives none).
func (m *Model) CallMethod(method string, x, y Array, opts ...CallOption) (Outputs, float64, error) {
	if m == nil {
		return nil, math.NaN(), nilModel()
	}
	md, err := coreMethod(m.EstimatorName(), method)
	if err != nil {
		return nil, math.NaN(), err
	}
	return m.callDynamic(md, x, y, opts)
}

// callSelf is a generated method that answers the estimator itself (Python's `return self`: Sequential's layer
// builders, compile and add, a block's to / load_state_dict; lane go-api, which offers them): THE DYNAMIC CALL with the
// method's generated data (callDynamic: one mojolearn_member_call_named, its arrays in the ARRAY BLOCK, any RESULT
// freed), answering only whether it succeeded. The member cases replay these methods through the same call.
func (m *Model) callSelf(md *methodInfo, x, y Array, opts []CallOption) error {
	_, _, err := m.callDynamic(md, x, y, opts)
	return err
}

// firstArray is the one array output of a dynamic call (callDynamic's Outputs: a fit's training output read from its
// RESULT), nil when it answered none; its warnings are the model's already (withNotices).
func firstArray(out Outputs, _ float64, err error) (Array, error) {
	if err != nil {
		return nil, err
	}
	for _, o := range out { // small-loop(the call's output and its warnings entry)
		if o.Warnings == nil && !o.Absent && o.Array != nil {
			return o.Array, nil
		}
	}
	return nil, nil
}

// namedKeywordArrays is a method's NAMED array block given as one map (Python's one dict argument: a block's
// load_state_dict(state_dict)) as one KeywordArrays option per entry, in the keys' sorted order (namedArrays: a Go map
// has no order; the core matches the names), before opts; blockOf sends each under its name, by view, no copy (a nil
// entry is absent). Audit go-api: a method of form self with a named block was not offered.
func namedKeywordArrays(named map[string]Array, opts []CallOption) []CallOption {
	arrays, keys := namedArrays(named)
	out := make([]CallOption, 0, len(keys)+len(opts))
	for i, k := range keys { // driver-loop: over the caller's named arrays (one block's few), once per call
		out = append(out, KeywordArrays(k, arrays[i]))
	}
	return append(out, opts...)
}

// callDynamic is CallMethod's call once the method's data is known (CallMethod: asked of the core by name; a generated
// method: its own; lane go-api moved the body here unchanged): a plain fit or a partial fit is Model.fit, every other
// call ONE mojolearn_member_call_named with the call's keyword arrays in its array block and a RESULT, read once.
func (m *Model) callDynamic(md *methodInfo, x, y Array, opts []CallOption) (Outputs, float64, error) {
	if m == nil {
		return nil, math.NaN(), nilModel()
	}
	block := false
	for _, o := range opts { // small-loop(the call's few options)
		block = block || o.isA
	}
	if md.op == opPartialFit || (md.op == opFit && md.fitOutput == 0 && !block) {
		_, err := m.fit(md, x, y, opts)
		return Outputs{}, math.NaN(), err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, math.NaN(), err
	}
	xv, err := viewOf(x)
	if err != nil {
		return nil, math.NaN(), err
	}
	yv, err := yViewOf(y)
	if err != nil {
		return nil, math.NaN(), err
	}
	weight, keys, values, err := splitCall(md, opts)
	if err != nil {
		return nil, math.NaN(), err
	}
	wv, err := yViewOf(weight)
	if err != nil {
		return nil, math.NaN(), err
	}
	p, err := pack(keys, values)
	if err != nil {
		return nil, math.NaN(), err
	}
	defer p.free()
	pinViews(&p.pin, xv, yv, wv)
	b, err := blockOf(opts, &p.pin)
	if err != nil {
		return nil, math.NaN(), err
	}
	result, value, err := m.callNamedBlock(md, xv, yv, wv, p, b, &p.pin, true)
	if err != nil {
		return nil, math.NaN(), err
	}
	if result == 0 {
		return Outputs{}, value, nil
	}
	defer C.mojolearn_result_free(result)
	out, err := resultOutputs(result, nil)
	if err != nil {
		return nil, math.NaN(), err
	}
	out, err = withNotices(out, result, m, md.readsNotices())
	return out, value, err
}

// callLabelSets is THE LABEL SETS call (lane thin8-g1, after core8: MultiLabelBinarizer's Fit / Transform /
// FitTransform): y one Array per sample (its labels: a Vector of numbers or Labels), each one entry of the call's ARRAY
// BLOCK named "y" (KeywordArrays: a view, pinned, no copy), no X and no y; the core joins them (their counts and
// labels) across its workers. ONE call (callNamed: a fit's warnings read); every output kept by name, read once.
// (Deleted: the caller's flatten of the sets into one y and their counts X.)
func (m *Model) callLabelSets(md *methodInfo, y []Array, opts []CallOption) (Outputs, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	_, keys, values, err := splitCall(md, opts)
	if err != nil {
		return nil, err
	}
	p, err := pack(keys, values)
	if err != nil {
		return nil, err
	}
	defer p.free()
	b, err := blockOf([]CallOption{KeywordArrays("y", y...)}, &p.pin)
	if err != nil {
		return nil, err
	}
	none := arrayView{absent: true}
	result, _, err := m.callNamedBlock(md, none, none, none, p, b, &p.pin, true)
	if err != nil || result == 0 {
		return Outputs{}, err
	}
	defer C.mojolearn_result_free(result)
	out, err := resultOutputs(result, nil)
	if err != nil {
		return nil, err
	}
	return withNotices(out, result, m, md.readsNotices())
}

// callNamed is THE ONE mojolearn_member_call_named of a fit or a method given its packed values and its array block
// (lane thin8-g1: was written out twice, in fitArrays and CallMethod): a FIT's flags carry its fit output and ask its
// warnings (read here after a successful fit), a PARTIAL step's carry no query (the core takes the step here, its op
// says it; capi-root2 / core8), any other method's its query + 1. keep: a RESULT asked (its handle answered; the
// caller frees it), else none. The caller holds m.mu; every buffer is pinned on pin. Once per call.
func (m *Model) callNamedBlock(md *methodInfo, xv, yv, wv arrayView, p *packed, b arrayBlock, pin *runtime.Pinner,
	keep bool) (C.int64_t, float64, error) {
	flags := md.queryFlags()
	do := m.do
	yword := C.int64_t(yv.dtype)
	fit := md.op == opFit || md.op == opPartialFit
	noticed := md.readsNotices()
	if fit {
		flags = C.MOJOLEARN_CALL_NOTICES
		if md.op == opFit {
			flags |= C.int64_t(md.fitOutput)
		}
		yword = yFitWord(yv)
	} else if noticed {
		// audit go-api: a method that answers the estimator itself asks for its warnings too (its query kept; y as
		// given, never a fit's Y_MATRIX word), as the Rust adapter's call_self does
		flags |= C.MOJOLEARN_CALL_NOTICES
	}
	if noticed {
		m.noticed = false
		do = m.doNoticed
	}
	family := C.int64_t(m.family)
	state := C.int64_t(m.state.Load())
	na := C.int64_t(len(b.ptrs))
	xs := xStrided(xv, pin) // (a rank-3 X as ONE strided descriptor)
	value := C.double(math.NaN())
	var result C.int64_t
	var resultPtr *C.int64_t
	if keep {
		resultPtr = &result
	}
	err := do("call_named", func() C.int64_t {
		var kPtr **C.char
		var aPtr *unsafe.Pointer
		var rPtr, dPtr *C.int64_t
		var sPtr **C.int64_t
		if na > 0 {
			kPtr, aPtr, rPtr, dPtr, sPtr = &b.keys[0], &b.ptrs[0], &b.ranks[0], &b.dtypes[0], &b.shapes[0]
		}
		return C.mojolearn_member_call_named(family, state, C.int64_t(md.op), xs.ptr, C.int64_t(xv.rows),
			C.int64_t(xv.cols), C.int64_t(xs.dtype), yv.ptr, C.int64_t(yv.rows), C.int64_t(yv.cols), yword, wv.ptr,
			C.int64_t(wv.rows*wv.cols), C.int64_t(wv.dtype), p.n(), p.keysPtr(), p.kindsPtr(), p.numbersPtr(),
			p.integersPtr(), p.textsPtr(), p.tuplesPtr(), p.handlesPtr(), na, kPtr, aPtr, rPtr, sPtr, dPtr, 0, nil,
			nil, nil, nil, flags, &value, resultPtr)
	})
	if err == nil && fit {
		m.fitted = true
	}
	if err == nil && noticed {
		err = m.readWarnings(state)
	}
	if err != nil {
		if result != 0 {
			C.mojolearn_result_free(result)
		}
		return 0, math.NaN(), err
	}
	return result, float64(value), nil
}
