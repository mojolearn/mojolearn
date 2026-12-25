// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// THE ADMIT CALL FORM AND THE WAVE-1 VALUES (hand-written, generic; lane wire-gen, 2026-12-07). The generated
// methods of a family whose methods are typed core admissions (docs/plans/SCHEMA_READER_SPEC.md C52-C59: ops.Session,
// the Mamba / Transformer blocks, the tokenizers, the byte language model, the Hugging Face readers) call
// Model.callAdmit: ONE mojolearn_member_call_named with no X, the method's values by name, its ARRAY BLOCK (the
// caller's arrays in the declared order, a variadic list last; named arrays with their keys), one dst per output of
// kind tensor / int (one int64) or state (two int64: family, handle) and a RESULT for tensors / data outputs. Nothing
// here names a method, a parameter or an output: the generated file passes the manifest's facts (the output kinds in
// order, the class each state output is). ABI 13 (wire-core, docs/plans/WIRE_WAVE1_CONTRACT.md A3): the array block and
// the dst block of mojolearn_member_call_named, MOJOLEARN_VALUE_TENSORS 10 and MOJOLEARN_VALUE_BYTES 15.
//
// Cost (Care): one C call per method call; the arrays are borrowed for the call (pinned, no copy); the dst words are
// one small Go slice; the RESULT is read once, by name, and freed.

package mojolearn

/*
#include <stdlib.h>
#include "mojolearn_core.h"
*/
import "C"

import (
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"reflect"
	"runtime"
	"sort"
	"unsafe"
)

// valueBytes is MOJOLEARN_VALUE_BYTES (ABI 13, wire-core): a list of byte strings that may hold NUL bytes. Written as
// a number until the header every build uses declares it.
const valueBytes = 15

// TensorIDs is a list of session tensor ids (Python's list of tensors given to one parameter): MOJOLEARN_VALUE_TENSORS.
// One id alone is Int(id).
func TensorIDs(ids ...int64) Value {
	return Value{kind: C.MOJOLEARN_VALUE_TENSORS, integer: int64(len(ids)), ints: ids}
}

// ByteStrings is a list of byte strings that may hold NUL bytes (Python's list of bytes: a vocabulary's tokens):
// MOJOLEARN_VALUE_BYTES (ABI 13). The items travel back to back with their lengths, borrowed for the call.
func ByteStrings(items ...[]byte) Value {
	v := Value{kind: valueBytes, integer: int64(len(items))}
	for _, it := range items {
		v.bytes = append(v.bytes, it...)
		v.ints = append(v.ints, int64(len(it)))
	}
	return v
}

// (Deleted, thin4-g1: Ragged and RaggedIDs, the join of a ragged X's items into one 1 x total X and their lengths y:
// the generated ragged methods take the items and callRagged sends them as the call's array list; the core joins.)

// AdmitResult is what one admit call answers, in the method's output order: Words[k] the int64 word(s) of a dst
// output (a tensor id, an int; a state's handle is wrapped in States[k]), States[k] the new object of a state output
// (the caller owns it: Close), Outputs the RESULT fields (tensors and data outputs) by name, Value a scalar output.
type AdmitResult struct {
	Words   []int64
	States  []Estimator
	Outputs Outputs
	Value   float64
}

// Tensor is output k's tensor id.
func (r *AdmitResult) Tensor(k int) int64 { return r.Words[k] }

// TensorValue is a tensor of a Session (its id) among a function's arguments, told from the number:
// s.Function("fft.rfft", nil, TensorValue(x)).
func TensorValue(id int64) Value { return treeLeaf(C.MOJOLEARN_TREE_TENSOR, "", id) }

// SparseTensor is a sparse matrix whose parts are tensors of a Session, by the names of SciPy's parts, for a function's
// argument; format is "csr", "csc", or "coo", whose indices are the columns and indptr the rows. shape is
// ValueList(Int(rows), Int(columns)), or a tensor holding them. Rows and columns count from 0.
func SparseTensor(data, indices, indptr, shape Value, format string) Value {
	minor, major := "indices", "indptr"
	if format == "coo" {
		minor, major = "col", "row"
	}
	return ValueDict([]string{"@sparse", "data", minor, major, "shape"},
		[]Value{Str(format), data, indices, indptr, shape})
}

// SessionAnswer is what a function of the library answers in a Session: its tensors in the reference's order, and their
// names beside them (a part of one output as "name.part": a sparse matrix's "lap.indptr").
type SessionAnswer struct {
	Tensors []int64
	Names   []string
}

// Tensor is the tensor named name (false: the function answered none).
func (a *SessionAnswer) Tensor(name string) (int64, bool) {
	for k, n := range a.Names {
		if n == name {
			return a.Tensors[k], true
		}
	}
	return 0, false
}

// sessionCall is a Session's call of the function at path: args its arguments in the reference's order, named those
// given by its names. The core binds them.
func (m *Model) sessionCall(md *methodInfo, outs []admitOut, path string, named map[string]Value, args []Value) (*SessionAnswer, error) {
	keys, values := make([]string, 0, len(named)), make([]Value, 0, len(named))
	for k, v := range named {
		keys, values = append(keys, k), append(values, v)
	}
	r, err := m.callAdmit(md, nil, nil, outs, []CallOption{Keyword("function", Str(path)),
		Keyword("positional", ValueList(args...)), Keyword("arguments", ValueDict(keys, values))})
	if err != nil {
		return nil, err
	}
	answer := &SessionAnswer{}
	if ids, ok := r.Outputs.Get("outputs"); ok {
		answer.Tensors, _ = int64Words(ids.Array)
	}
	if names, ok := r.Outputs.Get("names"); ok {
		if texts, ok := names.Array.(Labels); ok {
			answer.Names = texts
		}
	}
	return answer, nil
}

// admitOut is one output of an admit method as the generated file states it: its C55 kind and, for a state, the class
// the new object is (manifest "kind_name").
type admitOut struct {
	kind  string
	class string
}

// callAdmit runs an admit method (C59): op and query as the generated methodInfo gives them, the values by name
// (opts: the required ones the generated method sends first, then the caller's), the array block (nil entries: an
// absent optional array; keys non-nil: named arrays), and the outputs' kinds.
func (m *Model) callAdmit(md *methodInfo, arrays []Array, keys []string, outs []admitOut, opts []CallOption) (*AdmitResult, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	_, vkeys, values, err := splitCall(md, opts)
	if err != nil {
		return nil, err
	}
	var pin runtime.Pinner
	defer pin.Unpin()
	// the caller's keyword arrays (KeywordArrays) join the block BY NAME after the declared ones (lane adopt-go-cpp,
	// core-forms "call_admit's keyword arrays": they were dropped); declared arrays given positionally then go with the
	// key "" (the core's member_array_block takes positional entries before named ones)
	extra, err := blockOf(opts, &pin)
	if err != nil {
		return nil, err
	}
	n := len(arrays)
	total := n + len(extra.ptrs)
	b := arrayBlock{ptrs: make([]unsafe.Pointer, n, total), ranks: make([]C.int64_t, n, total),
		dtypes: make([]C.int64_t, n, total), shapes: make([]*C.int64_t, n, total)}
	// driver-loop: over the method's arrays (a few; a block's weights list)
	for i, a := range arrays {
		if a == nil {
			continue
		}
		v, err := givenViewOf(a)
		if err != nil {
			return nil, err
		}
		// (lane go-mixins: the keyword arrays' rank rule, memberExtents: a Vector at rank 1, a Matrix (n x 1 included)
		// and a Table at rank 2, a Tensor its own extents; was every non-tensor at rank 2, a Vector as (n, 1))
		b.ptrs[i], b.ranks[i], b.shapes[i], b.dtypes[i] = blockWord(v, memberExtents(v), &pin)
	}
	if keys != nil || len(extra.ptrs) > 0 {
		// the names: interned (keyCString, as blockOf's: a method's declared names and a block's own keys)
		b.keys = make([]*C.char, n, total)
		empty := keyCString("")
		for i := range b.keys { // small-loop(the method's declared arrays)
			b.keys[i] = empty
			if i < len(keys) {
				b.keys[i] = keyCString(keys[i])
			}
		}
		b.keys = append(b.keys, extra.keys...)
		b.ptrs = append(b.ptrs, extra.ptrs...)
		b.ranks = append(b.ranks, extra.ranks...)
		b.dtypes = append(b.dtypes, extra.dtypes...)
		b.shapes = append(b.shapes, extra.shapes...)
	}
	// the dst block: one or two int64 words per tensor / int / state output (words[2k], words[2k+1] of one slice),
	// every other output absent (NULL)
	nd := len(outs)
	words := make([]C.int64_t, 2*nd+2)
	pin.Pin(&words[0])
	one, two := &words[2*nd], &words[2*nd+1]
	*one, *two = 1, 2
	d := dstBlock{ptrs: make([]unsafe.Pointer, nd), ranks: make([]C.int64_t, nd), dtypes: make([]C.int64_t, nd),
		shapes: make([]*C.int64_t, nd)}
	for k, o := range outs { // small-loop(the method's outputs)
		switch o.kind {
		case "tensor", "int":
			d.shapes[k] = one
		case "state":
			d.shapes[k] = two
		default:
			continue
		}
		d.ptrs[k] = unsafe.Pointer(&words[2*k])
		d.ranks[k] = 1
		d.dtypes[k] = C.MOJOLEARN_DTYPE_I64
	}
	none := arrayView{absent: true}
	// lane adopt-go-cpp: THE ONE C CALL (invoke; was this function's own copy of the pack, the call and its error rule)
	result, value, err := m.invoke(md.op, md.queryFlags(), none, none, none, vkeys, values, b, d, &pin, true, true)
	if err != nil {
		return nil, err
	}
	if result != 0 {
		// (lane adopt-go-cpp: freed on every path, a refused class read below included; it was freed only at the end)
		defer C.mojolearn_result_free(result)
	}
	out := &AdmitResult{Words: make([]int64, nd), States: make([]Estimator, nd), Value: value}
	for k, o := range outs {
		if d.ptrs[k] == nil {
			continue
		}
		if o.kind == "state" {
			fam, h := int64(words[2*k]), int64(words[2*k+1])
			out.Words[k] = h
			if h != 0 {
				// the core names the new state's class (wrapClass: mojolearn_estimator_class), o.class the manifest's
				sm, err := wrapClass(C.int64_t(fam), C.int64_t(h))
				if err != nil {
					// the states not yet wrapped are freed too (wrapClass freed its own; the wrapped ones have their
					// finalizers): none leaks
					for j := k + 1; j < nd; j++ {
						if outs[j].kind == "state" && words[2*j+1] != 0 {
							fj, hj := words[2*j], words[2*j+1]
							_ = ccall("member_free", func() C.int64_t { return C.mojolearn_member_free(fj, hj) })
						}
					}
					return nil, err
				}
				out.States[k] = typed(sm)
			}
			continue
		}
		out.Words[k] = int64(words[2*k])
	}
	if result != 0 {
		if out.Outputs, err = resultOutputs(result, nil); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// namedArrays is a map of arrays as an array block with its keys (C54 "named": the core matches the names), in the
// keys' sorted order so a call is the same every time.
func namedArrays(m map[string]Array) ([]Array, []string) {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	arrays := make([]Array, len(keys))
	for i, k := range keys {
		arrays[i] = m[k]
	}
	return arrays, keys
}

// appendNamedArray adds one declared array of a named block under its core name (lane fix-cpp-args: the conformal
// X_train / y_train, MoEBlock's router); a nil one (an optional array not given) adds nothing, as Python's block holds
// only what it was given.
func appendNamedArray(arrays []Array, keys []string, key string, a Array) ([]Array, []string) {
	if a == nil {
		return arrays, keys
	}
	return append(arrays, a), append(keys, key)
}

// appendArrayEntries adds a caller-named map's entries to a named block after its declared arrays, in the keys'
// sorted order; a key the block already holds is skipped (one array per key, the first given: Python's
// _dict_of_block). A linear look over the block's few keys, once per entry of the call.
func appendArrayEntries(arrays []Array, keys []string, m map[string]Array) ([]Array, []string) {
	more, extra := namedArrays(m)
	for i, k := range extra {
		held := false
		for _, have := range keys {
			if have == k {
				held = true
				break
			}
		}
		if !held {
			arrays, keys = append(arrays, more[i]), append(keys, k)
		}
	}
	return arrays, keys
}

// JSON is a JSON document the core answers (manifest "text": "json"): Go's raw JSON value, for encoding/json.
type JSON = json.RawMessage

// State is the new object a function's (or a RESULT method's) "state" output holds (two int64 words: family,
// handle; WIRE_WAVE1_CONTRACT.md A3.5): the generated type of its class, which the caller owns and closes.
func (o Outputs) State(name string) (Estimator, error) {
	out, ok := o.Get(name)
	if !ok || out.Array == nil {
		return nil, nil
	}
	w, ok := int64Words(out.Array)
	if !ok || len(w) != 2 {
		return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: output %s holds no (family, handle) pair", name))
	}
	sm, err := wrapClass(C.int64_t(w[0]), C.int64_t(w[1]))
	if err != nil {
		return nil, err
	}
	return typed(sm), nil
}

// stateAs is a function's ONE new state, output `name` (read_h5ad's adata, import_model's program), as the model of
// type T: its generated type (*SingleCellData) or Estimator. The generated function that answers one state returns it
// (audit w632a), as Python's returns its object; the model owns the state (Outputs.State). No single state, or one of
// another class, is refused in words.
func stateAs[T Estimator](o Outputs, name string) (T, error) {
	var zero T
	e, err := o.State(name)
	if err != nil {
		return zero, err
	}
	if e == nil {
		return zero, newError("RuntimeError", fmt.Sprintf("mojolearn: output %s holds no state", name))
	}
	t, ok := e.(T)
	if !ok {
		return zero, newError("TypeError", fmt.Sprintf("mojolearn: output %s holds a %T, not a %T", name, e, zero))
	}
	return t, nil
}

// ---- lane adapt2 (2026-12-07): the second wave's forms (tools/ops/adapter_templates/plan.py names each) ----------

// (ABI 14, lane adapters2: bindHeld, the second call that bound the kept arrays, is gone: they are the construction's
// array block, newModelBlock; the model keeps them in m.held.)

// heldArrays are the arrays the construction keeps, passed in place of a method's "held" array.
func (m *Model) heldArrays() []Array {
	if m == nil {
		return nil
	}
	return m.held
}

// holdMore keeps the arrays a method added to the held ones (lane w667, the manifest's "holds": an optimizer's
// AddParamGroup), after the core took them: every later "held" block passes them after the others, in this order.
// The caller's own slices, kept as the construction's are; nothing copied.
func (m *Model) holdMore(arrays []Array) {
	if m == nil {
		return
	}
	m.held = append(m.held, arrays...)
}

// heldOf is the arrays ANOTHER estimator keeps (adapters4, genfix4 G4-2, the manifest's "held_by": GradScaler.Step's
// optimizer passes its own params first in the block); none for nil or an estimator that keeps none (the core then
// refuses the call in its words). The caller's own slices, nothing copied.
func heldOf(e Estimator) []Array {
	if e == nil {
		return nil
	}
	return e.base().heldArrays()
}

// TupleTexts is a keyword whose value is a list of tuples (offer.tuple_texts, nn1b W4; give an int field as
// strconv.FormatInt's text): ONE nested value, a list of tuples of texts, which the core reads (lane w712, deleted: each
// tuple's fields joined by a separator here).
func TupleTexts(tuples ...[]string) Value {
	rows := make([]Value, len(tuples))
	for i, t := range tuples { // small-loop(the tuples of one parameter value, once per call)
		fields := make([]Value, len(t))
		for j, s := range t { // small-loop(one tuple's two or three fields)
			fields[j] = Str(s)
		}
		rows[i] = ValueTuple(fields...)
	}
	return ValueList(rows...)
}

// Decimal is an integer beyond int64 (a function parameter the manifest marks "lent_text": a seed up to 2^64 - 1) as
// its decimal text; the core reads the digits.
func Decimal(digits string) Value { return Str(digits) }

// digestTree is digest(value)'s argument as the core takes it (lane adapters-thin, row 6, plan "tree_filled"): a
// numeric Array of float32 / float64 / int32 / int64 goes as the value itself (whole); any other value as ONE TREE of
// it (the runtime's one tree packer: the leaf kinds MOJOLEARN_TREE_BYTES / _BIGINT / _RECORD / _OTHER) and the arrays
// inside it (an ARRAY node's word its index in items). The core writes the structure text from the tree. Go's values
// map to the tree's nodes: nil, bool, the ints, *big.Int, the floats, string, []byte, []bool and an Array (array
// items), []any (a list), map[string]any (a dict, its keys in sorted order: the core hashes a dict by name), a Value
// tree (ValueList / ValueDict, in the caller's order), a struct (a record: its type's name and every exported field),
// anything else by its type's name. (Deleted: DigestEntry / DigestDict / DigestRecord and the structure encoder.)
func digestTree(value any) (whole Array, tree Value, items []Array, err error) {
	// lane w669 (task L2 (B)): a list of texts ([]string, or Labels) goes as ONE TEXT array, the core's text digest
	// (the same 64 hex digits as Python's digest of the same list); a nil []string is the empty list
	if s, ok := value.([]string); ok {
		if s == nil {
			s = []string{}
		}
		value = Labels(s)
	}
	if a, ok := value.(Array); ok && a != nil {
		switch a.DType() {
		case Float32, Float64, Int32, Int64, Text:
			return a, Value{}, nil, nil
		}
	}
	var node func(v any) Value
	node = func(v any) Value {
		switch x := v.(type) {
		case nil:
			return None()
		case Value:
			return x
		case bool:
			return Bool(x)
		case int:
			return Int(int64(x))
		case int8:
			return Int(int64(x))
		case int16:
			return Int(int64(x))
		case int32:
			return Int(int64(x))
		case int64:
			return Int(x)
		case uint8:
			return Int(int64(x))
		case uint16:
			return Int(int64(x))
		case uint32:
			return Int(int64(x))
		case uint, uint64:
			// an int beyond int64 as its digits (MOJOLEARN_TREE_BIGINT); within it an INT
			if u := reflect.ValueOf(x).Uint(); u <= math.MaxInt64 {
				return Int(int64(u))
			}
			return treeLeaf(C.MOJOLEARN_TREE_BIGINT, fmt.Sprintf("%d", x), 0)
		case *big.Int:
			return treeLeaf(C.MOJOLEARN_TREE_BIGINT, x.String(), 0)
		case float32:
			return Float(float64(x))
		case float64:
			return Float(x)
		case string:
			return Str(x)
		case []byte:
			// thin3-core / thin4-g1: the bytes RAW, word 2 = their count + 1 (the core writes the hex; the hex
			// writer here deleted)
			return treeLeaf(C.MOJOLEARN_TREE_BYTES, string(x), int64(len(x))+1)
		case []bool:
			// a bool array DESCRIBED with MOJOLEARN_DTYPE_BOOL (the caller's bytes as they are, no copy)
			items = append(items, BoolVector(x))
			return treeLeaf(C.MOJOLEARN_TREE_ARRAY, "", int64(len(items)-1))
		case Array:
			items = append(items, x)
			return treeLeaf(C.MOJOLEARN_TREE_ARRAY, "", int64(len(items)-1))
		case []any:
			list := make([]Value, len(x))
			for i, it := range x {
				list[i] = node(it)
			}
			return ValueList(list...)
		case map[string]any:
			keys := make([]string, 0, len(x))
			for k := range x {
				keys = append(keys, k)
			}
			sort.Strings(keys)
			values := make([]Value, len(keys))
			for i, k := range keys {
				values[i] = node(x[k])
			}
			return ValueDict(keys, values)
		}
		rv := reflect.ValueOf(v)
		if rv.Kind() == reflect.Pointer && !rv.IsNil() && rv.Elem().Kind() == reflect.Struct {
			rv = rv.Elem()
		}
		if rv.Kind() == reflect.Struct {
			// a Go struct is an object: its type's name and every exported field as Go holds it (the core's rule)
			t := rv.Type()
			var keys []string
			var values []Value
			for i := 0; i < t.NumField(); i++ {
				if t.Field(i).IsExported() {
					keys = append(keys, t.Field(i).Name)
					values = append(values, node(rv.Field(i).Interface()))
				}
			}
			return Value{kind: treeRecordKind, text: t.Name(), dictKeys: keys, list: values}
		}
		return treeLeaf(C.MOJOLEARN_TREE_OTHER, fmt.Sprintf("%T", v), 0)
	}
	root := node(value)
	return nil, Value{kind: treeRootKind, list: []Value{root}}, items, nil
}

// CheckResultObject is the check of a RESULT OBJECT (Python's OptimizeResult, QPResult, OverlapResult ... .check()):
// it answers from no fitted model, so nothing is compared; the core's report says why, in its words (genfix3 G3-3: the
// check function with estimator None and the result object's class name).
func CheckResultObject(class string, opts ...Option) (Outputs, error) {
	return Check(nil, nil, append([]Option{CheckEstimatorNone(), CheckResultClass(class)}, opts...)...)
}

// errAdmitShape is the refusal of a generated method whose caller gave a wrong count of variadic arrays.
func errAdmitShape(method string, want int) error {
	return newError("TypeError", fmt.Sprintf("mojolearn: %s takes %d arrays", method, want))
}
