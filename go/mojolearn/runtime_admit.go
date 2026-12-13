// SPDX-License-Identifier: Apache-2.0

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
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"reflect"
	"runtime"
	"sort"
	"strings"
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

// Ragged lays a list of byte strings out as the core's ragged pair (lm1 G4, manifest "ragged": {"X": "y"}): the items
// back to back as a 1 x total uint8 Matrix (X) and their lengths as an n x 1 int64 Matrix (y). No arithmetic on the
// data: a layout.
func Ragged(items [][]byte) (*Matrix[uint8], *Matrix[int64]) {
	total := 0
	for _, it := range items {
		total += len(it)
	}
	x := &Matrix[uint8]{Rows: 1, Cols: total, Data: make([]uint8, 0, total)}
	y := &Matrix[int64]{Rows: len(items), Cols: 1, Data: make([]int64, len(items))}
	for i, it := range items {
		x.Data = append(x.Data, it...)
		y.Data[i] = int64(len(it))
	}
	return x, y
}

// RaggedIDs is Ragged for lists of token ids (x_dtype "I64"): the ids back to back (1 x total) and the lengths.
func RaggedIDs(items [][]int64) (*Matrix[int64], *Matrix[int64]) {
	total := 0
	for _, it := range items {
		total += len(it)
	}
	x := &Matrix[int64]{Rows: 1, Cols: total, Data: make([]int64, 0, total)}
	y := &Matrix[int64]{Rows: len(items), Cols: 1, Data: make([]int64, len(items))}
	for i, it := range items {
		x.Data = append(x.Data, it...)
		y.Data[i] = int64(len(it))
	}
	return x, y
}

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
	_, vkeys, values := splitCall(opts)
	p, err := pack(vkeys, values)
	if err != nil {
		return nil, err
	}
	defer p.free()
	var pin runtime.Pinner
	defer pin.Unpin()
	n := len(arrays)
	ptrs := make([]unsafe.Pointer, n)
	ranks := make([]C.int64_t, n)
	dtypes := make([]C.int64_t, n)
	shapes := make([]*C.int64_t, n)
	var ckeys []*C.char
	// driver-loop: over the method's arrays (a few; a block's weights list)
	for i, a := range arrays {
		if a == nil {
			continue
		}
		v, err := a.view()
		if err != nil {
			return nil, err
		}
		v.pinTo(&pin)
		extents := v.extents
		if !v.tensor {
			extents = []C.int64_t{C.int64_t(v.rows), C.int64_t(v.cols)}
		}
		if v.ptr != nil {
			pin.Pin(v.ptr)
		}
		ptrs[i] = v.ptr
		ranks[i] = C.int64_t(len(extents))
		dtypes[i] = C.int64_t(v.dtype)
		if len(extents) > 0 {
			pin.Pin(&extents[0])
			shapes[i] = &extents[0]
		}
	}
	if keys != nil {
		ckeys = make([]*C.char, len(keys))
		for i, k := range keys {
			ckeys[i] = p.cstring(k)
		}
	}
	// the dst block: one or two int64 words per tensor / int / state output, every other output absent (NULL)
	words := make([][]C.int64_t, len(outs))
	dsts := make([]unsafe.Pointer, len(outs))
	dranks := make([]C.int64_t, len(outs))
	ddtypes := make([]C.int64_t, len(outs))
	dshapes := make([]*C.int64_t, len(outs))
	one := []C.int64_t{1}
	two := []C.int64_t{2}
	pin.Pin(&one[0])
	pin.Pin(&two[0])
	for k, o := range outs {
		switch o.kind {
		case "tensor", "int":
			words[k] = make([]C.int64_t, 1)
			dshapes[k] = &one[0]
		case "state":
			words[k] = make([]C.int64_t, 2)
			dshapes[k] = &two[0]
		default:
			continue
		}
		pin.Pin(&words[k][0])
		dsts[k] = unsafe.Pointer(&words[k][0])
		dranks[k] = 1
		ddtypes[k] = C.MOJOLEARN_DTYPE_I64
	}
	family := C.int64_t(m.family)
	state := C.int64_t(m.state.Load())
	var value C.double
	var result C.int64_t
	err = m.do("call_named", func() C.int64_t {
		var aPtr *unsafe.Pointer
		var kPtr **C.char
		var rPtr, dPtr *C.int64_t
		var sPtr **C.int64_t
		if n > 0 {
			aPtr, rPtr, dPtr, sPtr = &ptrs[0], &ranks[0], &dtypes[0], &shapes[0]
		}
		if len(ckeys) > 0 {
			kPtr = &ckeys[0]
		}
		var dstPtr *unsafe.Pointer
		var drPtr, ddPtr *C.int64_t
		var dsPtr **C.int64_t
		if len(outs) > 0 {
			dstPtr, drPtr, ddPtr, dsPtr = &dsts[0], &dranks[0], &ddtypes[0], &dshapes[0]
		}
		return C.mojolearn_member_call_named(family, state, C.int64_t(md.op), nil, 0, 0, C.MOJOLEARN_DTYPE_F32,
			nil, 0, 0, C.MOJOLEARN_DTYPE_F32, nil, 0, C.MOJOLEARN_DTYPE_F32, p.n(), p.keysPtr(), p.kindsPtr(),
			p.numbersPtr(), p.integersPtr(), p.textsPtr(), p.tuplesPtr(), p.handlesPtr(), C.int64_t(n), kPtr, aPtr,
			rPtr, sPtr, dPtr, C.int64_t(len(outs)), dstPtr, drPtr, dsPtr, ddPtr, md.queryFlags(), &value, &result)
	})
	if err != nil {
		return nil, err
	}
	out := &AdmitResult{Words: make([]int64, len(outs)), States: make([]Estimator, len(outs)), Value: float64(value)}
	for k, o := range outs {
		if words[k] == nil {
			continue
		}
		if o.kind == "state" {
			fam, h := int64(words[k][0]), int64(words[k][1])
			out.Words[k] = h
			if h != 0 {
				// the core names the new state's class (wrapClass: mojolearn_estimator_class), o.class the manifest's
				sm, err := wrapClass(C.int64_t(fam), C.int64_t(h))
				if err != nil {
					return nil, err
				}
				out.States[k] = typed(sm)
			}
			continue
		}
		out.Words[k] = int64(words[k][0])
	}
	if result != 0 {
		defer C.mojolearn_result_free(result)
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

// JSON is a JSON document the core answers (manifest "text": "json"): Go's raw JSON value, for encoding/json.
type JSON = json.RawMessage

// jsonText is a U8 output or attribute holding a JSON document (manifest "text": "json") as Go's raw JSON value.
func jsonText(b []uint8, err error) (JSON, error) {
	if err != nil {
		return nil, err
	}
	return json.RawMessage(b), nil // (b is the read's own new slice: lane adapters-cost, no second copy)
}

// utf8Text is a U8 output or attribute holding UTF-8 text (manifest "text": "utf8") as a Go string.
func utf8Text(b []uint8, err error) (string, error) {
	if err != nil {
		return "", err
	}
	return string(b), nil
}

// State is the new object a function's (or a RESULT method's) "state" output holds (two int64 words: family,
// handle; WIRE_WAVE1_CONTRACT.md A3.5): the generated type of its class, which the caller owns and closes.
func (o Outputs) State(name string) (Estimator, error) {
	out, ok := o.Get(name)
	if !ok || out.Array == nil {
		return nil, nil
	}
	w, ok := out.Array.(*Matrix[int64])
	if !ok || len(w.Data) != 2 {
		return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: output %s holds no (family, handle) pair", name))
	}
	sm, err := wrapClass(C.int64_t(w.Data[0]), C.int64_t(w.Data[1]))
	if err != nil {
		return nil, err
	}
	return typed(sm), nil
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

// heldOf is the arrays ANOTHER estimator keeps (adapters4, genfix4 G4-2, the manifest's "held_by": GradScaler.Step's
// optimizer passes its own params first in the block); none for nil or an estimator that keeps none (the core then
// refuses the call in its words). The caller's own slices, nothing copied.
func heldOf(e Estimator) []Array {
	if e == nil {
		return nil
	}
	return e.base().heldArrays()
}

// namedCounts is a construction value given as named arrays (offer.dict_delivered: Python's dict form) as the DICT the
// core takes at New (leftovers3 W-LO13: each name its element count, in namedArrays' order); the arrays themselves are
// the construction's block, which mojolearn_estimator_new_with_block delivers to the "delivered_by" method (adapters3,
// wire6 W6-4; deleted: deliverNamed, the second delivering call). Layout only: names and sizes.
func namedCounts(m map[string]Array) Value {
	arrays, keys := namedArrays(m)
	counts := make([]float64, len(keys))
	for i, a := range arrays {
		n := 1
		for _, e := range a.Shape() {
			n *= e
		}
		counts[i] = float64(n)
	}
	return Dict(keys, counts)
}

// TupleTexts is a keyword whose value is a list of tuples (offer.tuple_texts, nn1b W4): ONE TEXTS value, each tuple one
// text, its fields joined by the unit separator "\x1f" (give an int field as strconv.FormatInt's text). The core splits
// them.
func TupleTexts(tuples ...[]string) Value {
	joined := make([]string, len(tuples))
	for i, t := range tuples {
		joined[i] = strings.Join(t, "\x1f")
	}
	return Texts(joined...)
}

// Decimal is an integer beyond int64 (a function parameter the manifest marks "lent_text": a seed up to 2^64 - 1) as
// its decimal text; the core reads the digits.
func Decimal(digits string) Value { return Str(digits) }

// dictAttribute is an attribute the manifest marks "dict_keys" (lack-b3 W-DICT): the float64 values read, by the
// manifest's keys in order (no values: an empty map). Decoding only.
func dictAttribute(m *Model, name string, keys []string) (map[string]float64, error) {
	values, err := attributeVector[float64](m, name)
	if err != nil {
		return nil, err
	}
	out := make(map[string]float64, len(keys))
	for i, k := range keys {
		if i >= len(values) {
			break
		}
		out[k] = values[i]
	}
	return out, nil
}

// DigestEntry is one (key, value) of a DigestDict.
type DigestEntry struct {
	Key   any
	Value any
}

// DigestDict is a dict given to Digest in the caller's order (Python's dict); a Go map[string]any is taken too, in its
// keys' sorted order (the core's walk hashes the leaves in name order, so a dict's order does not change the digest).
type DigestDict []DigestEntry

// DigestRecord is Python's result object given to Digest: its class name and its public fields in order.
type DigestRecord struct {
	Class  string
	Fields []DigestEntry
}

// digestParts is THE ONE ENCODER of this adapter (offer.DIGEST_STRUCTURE, core/runtime_digest_value.mojo): a numeric
// Array of float32 / float64 / int32 / int64 goes as the value itself (whole); any other value as its structure text
// and the arrays inside it. It reads the value's structure only; nothing is computed.
func digestParts(value any) (whole Array, structure string, items []Array) {
	if a, ok := value.(Array); ok && a != nil {
		switch a.DType() {
		case Float32, Float64, Int32, Int64:
			return a, "", nil
		}
	}
	var b strings.Builder
	var node func(v any)
	hexs := func(raw []byte) {
		b.WriteString(hex.EncodeToString(raw))
		b.WriteByte(';')
	}
	node = func(v any) {
		switch x := v.(type) {
		case nil:
			b.WriteByte('N')
		case bool:
			if x {
				b.WriteByte('T')
			} else {
				b.WriteByte('F')
			}
		case int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64:
			fmt.Fprintf(&b, "i%d;", x)
		case *big.Int:
			b.WriteString("i" + x.String() + ";")
		case float32:
			fmt.Fprintf(&b, "f%016x", math.Float64bits(float64(x)))
		case float64:
			fmt.Fprintf(&b, "f%016x", math.Float64bits(x))
		case string:
			b.WriteByte('s')
			hexs([]byte(x))
		case []byte:
			b.WriteByte('b')
			hexs(x)
		case []bool:
			// ABI 14 (lane adapters2; WIRE_MOVE_CONTRACT.md A5): every array leaf is `a<k>;`, a bool array DESCRIBED with
			// MOJOLEARN_DTYPE_BOOL (nonzero true: the caller's bytes as they are, no copy)
			fmt.Fprintf(&b, "a%d;", len(items))
			items = append(items, BoolVector(x))
		case Array:
			fmt.Fprintf(&b, "a%d;", len(items))
			items = append(items, x)
		case []any:
			fmt.Fprintf(&b, "l%d;", len(x))
			for _, it := range x {
				node(it)
			}
		case DigestDict:
			fmt.Fprintf(&b, "d%d;", len(x))
			for _, e := range x {
				node(e.Key)
				node(e.Value)
			}
		case map[string]any:
			keys := make([]string, 0, len(x))
			for k := range x {
				keys = append(keys, k)
			}
			sort.Strings(keys)
			fmt.Fprintf(&b, "d%d;", len(keys))
			for _, k := range keys {
				node(k)
				node(x[k])
			}
		case DigestRecord:
			// ABI 14 (lane adapters2; core-admission row 10): an object is the record node `r<hex class>;<n>;` and
			// every (field, value) pair as given; the core applies the object rule (which fields count)
			b.WriteByte('r')
			hexs([]byte(x.Class))
			fmt.Fprintf(&b, "%d;", len(x.Fields))
			for _, e := range x.Fields {
				node(e.Key)
				node(e.Value)
			}
		default:
			rv := reflect.ValueOf(v)
			if rv.Kind() == reflect.Pointer && !rv.IsNil() && rv.Elem().Kind() == reflect.Struct {
				rv = rv.Elem()
			}
			if rv.Kind() == reflect.Struct {
				// a Go struct is an object: its type's name and every exported field as Go holds it (the core's rule)
				t := rv.Type()
				var fields []int
				for i := 0; i < t.NumField(); i++ {
					if t.Field(i).IsExported() {
						fields = append(fields, i)
					}
				}
				b.WriteByte('r')
				hexs([]byte(t.Name()))
				fmt.Fprintf(&b, "%d;", len(fields))
				for _, i := range fields {
					node(t.Field(i).Name)
					node(rv.Field(i).Interface())
				}
				return
			}
			b.WriteByte('o')
			hexs([]byte(fmt.Sprintf("%T", v)))
		}
	}
	node(value)
	return nil, b.String(), items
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
