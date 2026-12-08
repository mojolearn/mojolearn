// SPDX-License-Identifier: Apache-2.0

// The wave-4 forms (lane forms-a, runtime_forms.go): one light case per form, none of which needs a fitted model.

package mojolearn

import (
	"reflect"
	"testing"
	"unsafe"
)

// THE FOLDS WORDS (MOJOLEARN_VALUE_FOLD_PAIRS 17): [P, train counts, test counts, train rows, test rows] at tuples[i],
// integers[i] their count.
func TestFoldPairsAreTheHeadersFoldsWords(t *testing.T) {
	v := FoldPairs(FoldPair{Train: []int64{0, 1}, Test: []int64{2}}, FoldPair{Train: []int64{2}, Test: []int64{0, 1}})
	p, err := pack([]string{"cv"}, []Value{v})
	if err != nil {
		t.Fatal(err)
	}
	defer p.free()
	want := []int64{2, 2, 1, 1, 2, 0, 1, 2, 2, 0, 1}
	if int64(p.kinds[0]) != 17 || int64(p.integers[0]) != int64(len(want)) || p.tuples[0] == nil {
		t.Fatalf("kind %d count %d; want 17 and %d words", p.kinds[0], p.integers[0], len(want))
	}
	if got := unsafe.Slice((*int64)(unsafe.Pointer(p.tuples[0])), len(want)); !reflect.DeepEqual(got, want) {
		t.Errorf("folds words %v; want %v", got, want)
	}
}

// A float32 array is DESCRIBED (ARRAY | STRIDED, one mojolearn_strided over the caller's slice) and, on a
// construction, LENT with the model's own pin from 64 elements (the NN blocks' in-place state).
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
		data                       unsafe.Pointer
		dtype, rank, unit, flags   int64
		count, extent0, extent1    int64
		_                          [6]int64
		stride0, stride1           int64
	})(unsafe.Pointer(p.tuples[0]))
	if d.data != unsafe.Pointer(&state.Data[0]) || d.dtype != 0 || d.rank != 2 || d.extent0 != 8 || d.extent1 != 8 ||
		d.stride0 != 32 || d.stride1 != 4 {
		t.Errorf("descriptor %+v; want the caller's float32 rows, 8 x 8, byte strides 32 and 4", *d)
	}
	lent := lend(p, keys, values)
	if int64(p.kinds[0]) != 6|64|256 || int64(p.kinds[1]) != 6|64 || len(lent) != 1 || lent["conv_state"] == nil {
		t.Errorf("kinds %v, lent %v; want the 64-element state lent, the 2-element one not", p.kinds, lent)
	}
	held := pinLent(nil, lent, "clone:")
	unpinAll(held)
	unpinAll(lent)
}

// The containers (plan.container_of): a slice of the item type, a tuple of mixed items, one slice per row (pairs
// for a flat vector), a dict of two reads, a text tuple; None stays nil.
func TestTheContainers(t *testing.T) {
	counts := &Matrix[float64]{Rows: 1, Cols: 2, Data: []float64{3, 0.5}}
	if v, err := vectorOf[int64](counts); err != nil || !reflect.DeepEqual(v, []int64{3, 0}) {
		t.Errorf("vectorOf[int64] = %v, %v", v, err)
	}
	if v, err := tupleOf(counts, []string{"int", "float"}); err != nil || !reflect.DeepEqual(v, []any{int64(3), 0.5}) {
		t.Errorf("tupleOf(int, float) = %#v, %v; want (int64 3, 0.5)", v, err)
	}
	flat := &Matrix[int64]{Rows: 4, Cols: 1, Data: []int64{8, 2, 7, 3}}
	if v, err := rowsOf[int64](flat, 0); err != nil || !reflect.DeepEqual(v, [][]int64{{8, 2}, {7, 3}}) {
		t.Errorf("rowsOf a flat vector = %v, %v; want its pairs", v, err)
	}
	runs := &Matrix[float64]{Rows: 1, Cols: 4, Data: []float64{10, 12, 0, -1.5}}
	if v, err := tupleRowsOf(runs, []string{"int", "int", "int", "float"}, 4); err != nil || len(v) != 1 ||
		!reflect.DeepEqual(v[0], []any{int64(10), int64(12), int64(0), -1.5}) {
		t.Errorf("tupleRowsOf one run = %#v, %v", v, err)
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

// A flat output cut by its lengths output (views, the lengths output then gone; CSI's edges one fewer than bins), and
// a container output presented once per call.
func TestAFunctionsOutputForms(t *testing.T) {
	out := Outputs{
		{Name: "edges", Array: &Matrix[float32]{Rows: 3, Cols: 1, Data: []float32{0.5, 1, 2}}},
		{Name: "n_bins", Array: &Matrix[int64]{Rows: 2, Cols: 1, Data: []int64{2, 3}}},
		{Name: "band", Array: &Matrix[float64]{Rows: 2, Cols: 1, Data: []float64{0.1, 0.9}}},
	}
	got, err := applyForms(out, []outputForm{{name: "edges", by: "n_bins", minus: 1},
		{name: "band", container: "tuple", items: []string{"float"}}}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := got.Get("n_bins"); ok {
		t.Errorf("the lengths output stayed among the outputs")
	}
	edges, _ := got.Get("edges")
	if len(edges.Parts) != 2 || edges.Parts[0].(*Matrix[float32]).Data[0] != 0.5 ||
		len(edges.Parts[1].(*Matrix[float32]).Data) != 2 {
		t.Errorf("edges parts %v; want [0.5] and [1 2]", edges.Parts)
	}
	band, _ := got.Get("band")
	if !reflect.DeepEqual(band.Container, []float64{0.1, 0.9}) {
		t.Errorf("band container %#v; want []float64{0.1, 0.9}", band.Container)
	}
}

// round 2 (lane wiring-core's output keys): a split by each item's END and by CSR offsets, a flag as a bool, a handle
// of 0 as no model.
func TestTheRoundTwoOutputForms(t *testing.T) {
	flat := func() *Matrix[int64] { return &Matrix[int64]{Rows: 5, Cols: 1, Data: []int64{7, 8, 9, 10, 11}} }
	out := Outputs{
		{Name: "train", Array: flat()},
		{Name: "train_ends", Array: &Matrix[int64]{Rows: 2, Cols: 1, Data: []int64{2, 5}}},
		{Name: "members", Array: flat()},
		{Name: "offsets", Array: &Matrix[int64]{Rows: 3, Cols: 1, Data: []int64{0, 1, 5}}},
		{Name: "converged", Scalar: 1},
		{Name: "splitter", Scalar: 0},
	}
	got, err := applyForms(out, []outputForm{{name: "train", by: "train_ends", ends: 1},
		{name: "members", by: "offsets", ends: 2}, {name: "converged", boolean: true},
		{name: "splitter", handle: true, handleFamily: 3, given: "cv"}}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	train, _ := got.Get("train")
	members, _ := got.Get("members")
	if len(train.Parts) != 2 || len(train.Parts[0].(*Matrix[int64]).Data) != 2 ||
		len(train.Parts[1].(*Matrix[int64]).Data) != 3 || len(members.Parts) != 2 ||
		len(members.Parts[0].(*Matrix[int64]).Data) != 1 || len(members.Parts[1].(*Matrix[int64]).Data) != 4 {
		t.Errorf("split by ends %v, by offsets %v; want 2+3 and 1+4", train.Parts, members.Parts)
	}
	if c, _ := got.Get("converged"); c.Container != true {
		t.Errorf("a flag output = %#v; want true", c.Container)
	}
	if s, _ := got.Get("splitter"); s.Container != nil {
		t.Errorf("a 0 handle = %#v; want no model", s.Container)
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
