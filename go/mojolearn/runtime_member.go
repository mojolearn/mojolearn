// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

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
	"fmt"
	"math"
	"runtime"
	"strings"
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

// blockWord is ONE array of an array block as the C call takes it (lane adapters-b-owed: the one builder of the
// member block, the construction's block, a method's admitted arrays and a function's arrays; each had its own copy):
// its data pointer, its rank and shape (ext, which the caller chose), its dtype word, with every buffer pinned on pin
// for the call (the view's descriptor buffers, its data and ext).
func blockWord(v arrayView, ext []C.int64_t, pin *runtime.Pinner) (unsafe.Pointer, C.int64_t, *C.int64_t, C.int64_t) {
	v.pinTo(pin)
	if v.ptr != nil {
		pin.Pin(v.ptr)
	}
	var shape *C.int64_t
	if len(ext) > 0 {
		pin.Pin(&ext[0])
		shape = &ext[0]
	}
	return v.ptr, C.int64_t(len(ext)), shape, C.int64_t(v.dtype)
}

// push appends one array (blockWord) under the C name key.
func (b *arrayBlock) push(key *C.char, v arrayView, ext []C.int64_t, pin *runtime.Pinner) {
	ptr, rank, shape, dtype := blockWord(v, ext, pin)
	b.keys = append(b.keys, key)
	b.ptrs = append(b.ptrs, ptr)
	b.ranks = append(b.ranks, rank)
	b.dtypes = append(b.dtypes, dtype)
	b.shapes = append(b.shapes, shape)
}

// memberExtents is the rank and shape of a block array as the caller's Array states it (a keyword array, a
// construction's array): a Tensor's own extents; a *Table (eval_set's X) rank 2 rows x cols whatever its width, its
// dtype word MOJOLEARN_X_TABLE (capi/mojolearn_core.h "A TABLE X"; lane forms-c); a Matrix rank 2, one column included
// (`matrix`, lane last-g1: never guessed from its width: an n x 1 Matrix went as a vector); a Vector rank 1.
func memberExtents(v arrayView) []C.int64_t {
	if len(v.extents) > 0 {
		return v.extents
	}
	if v.cols <= 1 && !v.matrix && v.dtype != C.MOJOLEARN_X_TABLE {
		return []C.int64_t{C.int64_t(v.rows)}
	}
	return []C.int64_t{C.int64_t(v.rows), C.int64_t(v.cols)}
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
		if strings.IndexByte(o.key, 0) >= 0 {
			// a name ends at its NUL (C.CString would cut it there in silence): refused
			return b, newError("ValueError", fmt.Sprintf("mojolearn: the array name %q holds a NUL byte", o.key))
		}
		for _, a := range o.arrays {
			v, err := givenViewOf(a)
			if err != nil {
				return b, err
			}
			if v.absent {
				continue
			}
			b.push(keyCString(o.key), v, memberExtents(v), pin)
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

// (Deleted, lane behind-c-a E1: firstArray, the one array of the dynamic call a fit output given arrays detoured
// through: Model.fit sizes and calls such a fit itself, mojolearn_member_call_form and the one named call.)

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
// method: its own; lane go-api moved the body here unchanged): every call, a plain fit and a partial step included,
// ONE mojolearn_member_call_named with the call's keyword arrays in its array block and a RESULT, read once.
func (m *Model) callDynamic(md *methodInfo, x, y Array, opts []CallOption) (Outputs, float64, error) {
	if m == nil {
		return nil, math.NaN(), nilModel()
	}
	// (lane behind-c-a E1: a plain fit given arrays takes them in the one call's array block. Lane adopt-go-cpp,
	// core-forms B2: a plain fit and a partial step are this one call too (callMethod: the fit's flags, its warnings
	// read), with a RESULT asked, so a fit whose schema states Python's result object (STL.fit's DecomposeResult)
	// answers its fields here, read once; any other fit keeps none. Deleted: the detour through Model.fit, which asked
	// no RESULT.)
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, math.NaN(), err
	}
	xv, err := givenViewOf(x)
	if err != nil {
		return nil, math.NaN(), err
	}
	yv, err := givenViewOf(y)
	if err != nil {
		return nil, math.NaN(), err
	}
	weight, keys, values, err := splitCall(md, opts)
	if err != nil {
		return nil, math.NaN(), err
	}
	wv, err := givenViewOf(weight)
	if err != nil {
		return nil, math.NaN(), err
	}
	var pin runtime.Pinner
	defer pin.Unpin()
	pinViews(&pin, xv, yv, wv)
	b, err := blockOf(opts, &pin)
	if err != nil {
		return nil, math.NaN(), err
	}
	result, value, err := m.callMethod(md, xv, yv, wv, keys, values, b, &pin)
	if err != nil {
		return nil, math.NaN(), err
	}
	if result == 0 {
		return Outputs{}, value, nil
	}
	defer C.mojolearn_result_free(result)
	// (lane fields-form: the RESULT's one read serves its fields and its "@result_class" form field)
	read, err := readResult(result)
	if err != nil {
		return nil, math.NaN(), err
	}
	out, err := read.outputs(nil)
	if err != nil {
		return nil, math.NaN(), err
	}
	if md.op == opFit {
		// core-forms B2: a fit's result object names its Python class in "@result_class" (a form field, listed after
		// the public fields by the one read): kept as an Output of that name, no call of its own
		if class := read.text("@result_class"); class != "" {
			out = append(out, Output{Name: "@result_class", Array: TextValue(class)})
		}
	}
	out, err = withNotices(out, result, m, md.readsNotices())
	return out, value, err
}

// callLabelSets is THE LABEL SETS call (lane thin8-g1, after core8: MultiLabelBinarizer's Fit / Transform /
// FitTransform): y one Array per sample (its labels: a Vector of numbers or Labels), each one entry of the call's ARRAY
// BLOCK named "y" (KeywordArrays: a view, pinned, no copy), no X and no y; the core joins them (their counts and
// labels) across its workers. ONE call (callMethod: a fit's warnings read); every output kept by name, read once.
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
	var pin runtime.Pinner
	defer pin.Unpin()
	b, err := blockOf([]CallOption{KeywordArrays("y", y...)}, &pin)
	if err != nil {
		return nil, err
	}
	none := arrayView{absent: true}
	result, _, err := m.callMethod(md, none, none, none, keys, values, b, &pin)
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

// callMethod is invoke (THE ONE C CALL, runtime.go) for a method given its generated data (the dynamic call, the
// label sets, a ragged X; lane adopt-go-cpp: was callNamedBlock, this runtime's second copy of the pack, the block, the
// C call and the error rule): a FIT's flags carry its fit output and ask its warnings, a PARTIAL step's ask them (the
// core takes the step, its op says it; capi-root2 / core8), a method that answers the estimator itself asks them with
// its query kept (audit go-api, as the Rust adapter's call_self), any other method's its query + 1. A RESULT is kept
// (its handle answered; the caller frees it) and the call's value answered. After a fit the model is fitted; a call
// that asked its warnings reads them. The caller holds m.mu; every buffer is pinned on pin. Once per call.
func (m *Model) callMethod(md *methodInfo, xv, yv, wv arrayView, keys []string, values []Value, b arrayBlock,
	pin *runtime.Pinner) (C.int64_t, float64, error) {
	flags := md.queryFlags()
	fit := md.op == opFit || md.op == opPartialFit
	noticed := md.readsNotices()
	if fit {
		flags = C.MOJOLEARN_CALL_NOTICES
		if md.op == opFit {
			flags |= C.int64_t(md.fitOutput)
		}
	} else if noticed {
		flags |= C.MOJOLEARN_CALL_NOTICES
	}
	result, value, err := m.invoke(md.op, flags, xv, yv, wv, keys, values, b, dstBlock{}, pin, true, true)
	if err != nil {
		return 0, math.NaN(), err
	}
	if fit {
		m.fitted = true
	}
	if noticed {
		if err := m.readWarnings(C.int64_t(m.state.Load())); err != nil {
			if result != 0 {
				C.mojolearn_result_free(result)
			}
			return 0, math.NaN(), err
		}
	}
	return result, value, nil
}
