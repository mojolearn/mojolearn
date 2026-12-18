// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// The wave-4 forms (lane forms-a, runtime_forms.go): one light case per form, none of which needs a fitted model.

package mojolearn

import (
	"reflect"
	"strings"
	"testing"
	"unsafe"
)

// EXPLICIT FOLDS as ONE TREE (lane adapters-thin, rows 7, 8): a LIST of pairs, each a LIST of two LISTS of INT nodes.
func TestFoldPairsAreOneTree(t *testing.T) {
	v := FoldPairs(FoldPair{Train: []int64{0, 1}, Test: []int64{2}}, FoldPair{Train: []int64{2}, Test: []int64{0, 1}})
	p, err := pack([]string{"cv"}, []Value{v})
	if err != nil {
		t.Fatal(err)
	}
	defer p.free()
	if int64(p.kinds[0]) != 16 || int64(p.integers[0]) != 13 || p.handles[0] == nil {
		t.Fatalf("kind %d count %d; want a TREE of 13 nodes", p.kinds[0], p.integers[0])
	}
	got := unsafe.Slice((*int64)(unsafe.Pointer(p.handles[0])), 8)
	if want := []int64{20 | 2<<8, 0, 20 | 2<<8, 0, 20 | 2<<8, 0, 0, 0}; !reflect.DeepEqual(got, want) {
		t.Errorf("folds tree words %v; want %v", got, want)
	}
}

// LISTS OF ID LISTS (2026-12-17; a list param whose schema items are "integer_lists": a tokenizer's decode_batch
// batch): ONE TREE, a LIST of LISTs of INT leaves, every id exact and each list its own length (an empty one too); a
// [][]int64 field of a typed struct is sent the same way. Worked by hand: [[256], [], [97, 0, 98]] is 8 nodes in
// pre-order, LIST(3) LIST(1) INT 256 LIST(0) LIST(3) INT 97 INT 0 INT 98 (MOJOLEARN_TREE_LIST 20, MOJOLEARN_VALUE_INT
// 0, a node's words kind | count << 8 and its exact value). The planted fault, the ids as one flat list (what a
// []float64 argument sent), is told apart: 5 nodes, not 8.
func TestIntegerListsAreOneTree(t *testing.T) {
	words := func(v Value) (int64, []int64) {
		p, err := pack([]string{"batch"}, []Value{v})
		if err != nil {
			t.Fatal(err)
		}
		defer p.free()
		if int64(p.kinds[0]) != 16 || p.handles[0] == nil {
			t.Fatalf("kind %d; want a TREE (16)", p.kinds[0])
		}
		n := int64(p.integers[0])
		got := unsafe.Slice((*int64)(unsafe.Pointer(p.handles[0])), 2*n)
		return n, append([]int64(nil), got...)
	}
	n, got := words(IntegerLists([]int64{256}, []int64{}, []int64{97, 0, 98}))
	want := []int64{20 | 3<<8, 0, 20 | 1<<8, 0, 0, 256, 20, 0, 20 | 3<<8, 0, 0, 97, 0, 0, 0, 98}
	if n != 8 || !reflect.DeepEqual(got, want) {
		t.Errorf("decode_batch tree: %d nodes %v; want 8 nodes %v", n, got, want)
	}
	if flat, _ := words(ValueList(Int(256), Int(97), Int(0), Int(98))); flat == n {
		t.Error("the ids as one flat list give the same tree: the check is blind")
	}
	type args struct {
		Batch Opt[[][]int64] `ml:"batch"`
	}
	s := paramSetOf(reflect.TypeOf(args{}))
	if s.err != nil || len(s.fields) != 1 || s.fields[0].kind != paramIntegerLists {
		t.Fatalf("a [][]int64 field: %v %+v; want one field of kind [][]int64", s.err, s.fields)
	}
	opts, err := structOptions(s, reflect.ValueOf(args{Batch: Some([][]int64{{256}, {}, {97, 0, 98}})}))
	if err != nil || len(opts) != 1 || !reflect.DeepEqual(opts[0].value, IntegerLists([]int64{256}, []int64{}, []int64{97, 0, 98})) {
		t.Errorf("the field sent %#v, %v; want the same TREE as IntegerLists", opts, err)
	}
}

// THE TYPED PARAMETER STRUCT (lane go-api, brief go-typed): the struct type is read once into its packed form; a field
// not given is not sent, NoneOf sends None, a []float64 is sent untyped in a constructor and in a method's Args alike
// (lane adopt-go-cpp, core-forms B5: the core chooses its kind), Set / Arg by name take the field's kind, and a struct
// of another method given to Args is refused in words.
func TestTheTypedParameterStruct(t *testing.T) {
	type params struct {
		A Opt[int]       `ml:"a"`
		B Opt[float64]   `ml:"b_b"`
		C Opt[string]    `ml:"c"`
		D Opt[[]float64] `ml:"d"`
	}
	typ := reflect.TypeOf(params{})
	s := paramSetOf(typ)
	if s.err != nil {
		t.Fatal(s.err)
	}
	if again := paramSetOf(typ); again != s {
		t.Error("a struct type was read twice")
	}
	opts, err := structOptions(s, reflect.ValueOf(params{A: Some(3), C: NoneOf[string](), D: Some([]float64{1, 2})}))
	if err != nil {
		t.Fatal(err)
	}
	var keys []string
	for _, o := range opts {
		keys = append(keys, o.key)
	}
	if !reflect.DeepEqual(keys, []string{"a", "c", "d"}) {
		t.Fatalf("sent %v; want a, c, d (b not given)", keys)
	}
	if !reflect.DeepEqual(opts[0].value, Int(3)) || !reflect.DeepEqual(opts[1].value, None()) ||
		!reflect.DeepEqual(opts[2].value, untypedNumbers([]float64{1, 2})) {
		t.Errorf("values %#v; want Int(3), None(), the untyped numbers (1, 2)", opts)
	}
	if v, err := s.valueOf("b_b", 2); err != nil || !reflect.DeepEqual(v, Float(2)) {
		t.Errorf("Set(\"b_b\", 2) = %#v, %v; want Float(2) (the field's kind)", v, err)
	}
	kw := paramSetOf(typ)
	keys, values, err := argsValues(kw, "fit", params{D: Some([]float64{1})}, nil, nil)
	if err != nil || !reflect.DeepEqual(keys, []string{"d"}) ||
		!reflect.DeepEqual(values[0], untypedNumbers([]float64{1})) {
		t.Errorf("Args = %v %#v, %v; want d as the untyped numbers (1)", keys, values, err)
	}
	type other struct {
		A Opt[int] `ml:"a"`
	}
	if _, _, err := argsValues(kw, "fit", other{}, nil, nil); err == nil || !strings.Contains(err.Error(), "fit takes") {
		t.Errorf("another struct given to Args: %v; want a TypeError naming the method", err)
	}
	if bad := paramSetOf(reflect.TypeOf(struct{ A int }{})); bad.err == nil {
		t.Error("a struct of no Opt field was taken as a parameter struct")
	}
}

// A float32 array is DESCRIBED (ARRAY | STRIDED, one mojolearn_strided over the caller's slice) and, on a
// construction, LENT with the model's own pin at every size (lane adapters-thin, row 9: the core decides view or copy).
func TestAFloat32ValueIsDescribedAndLent(t *testing.T) {
	state := &Matrix[float32]{Rows: 8, Cols: 8, Data: make([]float32, 64)}
	small := &Matrix[float32]{Rows: 2, Cols: 1, Data: []float32{1, 2}}
	keys := []string{"conv_state", "x"}
	values := []Value{Float32Value(state), Float32Value(small)}
	p, err := pack(keys, values)
	if err != nil {
		t.Fatal(err)
	}
	defer p.free()
	d := (*struct {
		data                     unsafe.Pointer
		dtype, rank, unit, flags int64
		count, extent0, extent1  int64
		_                        [6]int64
		stride0, stride1         int64
	})(unsafe.Pointer(p.tuples[0]))
	if d.data != unsafe.Pointer(&state.Data[0]) || d.dtype != 0 || d.rank != 2 || d.extent0 != 8 || d.extent1 != 8 ||
		d.stride0 != 32 || d.stride1 != 4 {
		t.Errorf("descriptor %+v; want the caller's float32 rows, 8 x 8, byte strides 32 and 4", *d)
	}
	lent := lend(p, keys, values)
	if int64(p.kinds[0]) != 6|64|256 || int64(p.kinds[1]) != 6|64|256 || len(lent) != 2 || lent["conv_state"] == nil {
		t.Errorf("kinds %v, lent %v; want both lent", p.kinds, lent)
	}
	held := pinLent(nil, lent, "clone:")
	unpinAll(held)
	unpinAll(lent)
}

// The keyed state map's reads (plan "keyed_states"): the keys a slice of the item type or a text tuple, a dict of two
// reads; None stays nil. (lane thin6-g1: tupleOf / rowsOf / tupleRowsOf deleted, every output container is the core's.)
func TestTheContainers(t *testing.T) {
	counts := &Matrix[float64]{Rows: 1, Cols: 2, Data: []float64{3, 0.5}}
	if v, err := vectorOf[int64](counts); err != nil || !reflect.DeepEqual(v, []int64{3, 0}) {
		t.Errorf("vectorOf[int64] = %v, %v", v, err)
	}
	if v, err := vectorOf[float64](nil); err != nil || v != nil {
		t.Errorf("a None read = %v, %v; want nil", v, err)
	}
	if v, err := textsOf(Labels{"lower", "upper"}); err != nil || !reflect.DeepEqual(v, []string{"lower", "upper"}) {
		t.Errorf("textsOf = %v, %v", v, err)
	}
	if d, err := dictOf([]int64{1, 2}, []string{"a", "b"}); err != nil || d[1] != "a" || d[2] != "b" {
		t.Errorf("dictOf = %v, %v", d, err)
	}
	if _, err := dictOf([]int64{1}, []string{"a", "b"}); err == nil {
		t.Errorf("a dict of 1 key and 2 values was made")
	}
}

// lane adapters-thin (K3): a sizes output leaves the outputs, a nested one (a split, a list and, thin6-core M1, a
// container output: causal's band) stays whole, as the core nested it.
func TestAFunctionsOutputForms(t *testing.T) {
	out := Outputs{
		{Name: "edges", Items: []Output{{Name: "0"}, {Name: "1"}}},
		{Name: "n_bins", Array: &Matrix[int64]{Rows: 2, Cols: 1, Data: []int64{2, 3}}},
		{Name: "band", Items: []Output{{Name: "0", Scalar: 0.1}, {Name: "1", Scalar: 0.9}}, Tuple: true},
	}
	got, err := applyForms(out, []outputForm{{name: "edges", nested: true}, {name: "n_bins", sizes: true},
		{name: "band", nested: true}}, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := got.Get("n_bins"); ok {
		t.Errorf("the sizes output stayed among the outputs")
	}
	if edges, _ := got.Get("edges"); len(edges.Items) != 2 {
		t.Errorf("edges items %v; want its two parts as read", edges.Items)
	}
	if band, _ := got.Get("band"); !band.Tuple || len(band.Items) != 2 || band.Items[1].Scalar != 0.9 {
		t.Errorf("band %#v; want the core's tuple (0.1, 0.9)", band)
	}
}

// round 2 (lane wiring-core's output keys): a handle of 0 as no model. (A flag is the core's BOOL scalar, thin6-core
// M3: function.call, no form.)
func TestTheRoundTwoOutputForms(t *testing.T) {
	out := Outputs{
		{Name: "splitter", Scalar: 0},
	}
	got, err := applyForms(out, []outputForm{{name: "splitter", handle: true, handleFamily: 3, given: "cv"}}, nil,
		nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if s, _ := got.Get("splitter"); s.Container != nil {
		t.Errorf("a 0 handle = %#v; want no model", s.Container)
	}
}

// lane thin3-g1 (rows 16-17): a state_family output is the core's int64 rows (family, handle); a 0 handle (a failed
// fit) is no model; a read that is no such rows is refused in words.
func TestStateRowsAreTheCoresPairs(t *testing.T) {
	out := Outputs{{Name: "estimator", Array: &Matrix[int64]{Rows: 2, Cols: 2, Data: []int64{5, 0, 7, 0}}}}
	got, err := applyForms(out, []outputForm{{name: "estimator", stateRows: true}}, nil, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	e, _ := got.Get("estimator")
	if models, ok := e.Container.([]Estimator); !ok || len(models) != 2 || models[0] != nil || models[1] != nil {
		t.Errorf("two failed fits = %#v; want two nil models", e.Container)
	}
	odd := Outputs{{Name: "estimator", Array: &Matrix[int64]{Rows: 3, Cols: 1, Data: []int64{5, 0, 7}}}}
	if _, err := applyForms(odd, []outputForm{{name: "estimator", stateRows: true}}, nil, nil, nil); err == nil {
		t.Errorf("an odd count of words was taken as (family, handle) rows")
	}
}

// THE RECORD SENT AS ITS PARTS: an Array is the whole; a Record (or a function's Outputs) gives its parts and no whole;
// any other value is refused in words.
func TestTheRecordSentAsItsParts(t *testing.T) {
	ptr := &Matrix[int64]{Rows: 2, Cols: 1, Data: []int64{0, 3}}
	r := RecordOf(Outputs{{Name: "atom_ptr", Array: ptr}, {Name: "n_molecules", Scalar: 1}})
	if w, err := wholeOf(r, "molecules"); err != nil || w != nil {
		t.Errorf("a Record's whole = %v, %v; want absent", w, err)
	}
	if partOf(r, "atom_ptr") != Array(ptr) || partOf(r, "bond_ptr") != nil {
		t.Errorf("a Record's parts: atom_ptr %v, bond_ptr %v", partOf(r, "atom_ptr"), partOf(r, "bond_ptr"))
	}
	smiles := Labels{"CCO"}
	if w, err := wholeOf(smiles, "molecules"); err != nil || w == nil || partOf(smiles, "atom_ptr") != nil {
		t.Errorf("an Array argument: whole %v, %v; want itself and no parts", w, err)
	}
	if _, err := wholeOf(3, "molecules"); err == nil {
		t.Errorf("an int was taken as molecules")
	}
}
