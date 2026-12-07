// SPDX-License-Identifier: Apache-2.0

// The Go runner of the cross-language identity cases (lane xlang-identity; contract:
// verification/records/cross_language_identity/README.md). Every case is made through the generated Go types
// (go/mojolearn/estimators_generated.go: NewRidge with options, Fit, Predict, Coef, ...); each output is the core's,
// written in the case's dtype, row-major, to <out_dir>/<case>.<output>.bin; <out_dir>/<case>.status is "ok" or the
// error's text.
//
//	xlang_go <cases_dir> <out_dir>
//
// The cases are cases_generated.go (tools/ops/gen_xlang_identity.py); the inputs' files and shapes are read from
// cases.json. Serial by nature: eight small fits sharing one library.
package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	ml "mojolearn.org/go/mojolearn"
)

type xlCase struct {
	id  string
	run func(*inputs, string) error
}

type arraySpec struct {
	File    string `json:"file"`
	DType   string `json:"dtype"`
	Shape   []int  `json:"shape"`
	Classes int    `json:"classes"`
}

type inputs struct {
	specs map[string]arraySpec
	f32   map[string]*ml.Matrix[float32]
	i32   map[string][]int32
}

func loadInputs(dir string) (*inputs, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "cases.json"))
	if err != nil {
		return nil, err
	}
	var doc struct {
		Arrays map[string]arraySpec `json:"arrays"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, err
	}
	in := &inputs{specs: doc.Arrays, f32: map[string]*ml.Matrix[float32]{}, i32: map[string][]int32{}}
	for name, s := range doc.Arrays {
		data, err := os.ReadFile(filepath.Join(dir, s.File))
		if err != nil {
			return nil, err
		}
		n := 1
		for _, e := range s.Shape {
			n *= e
		}
		if len(data) != 4*n {
			return nil, fmt.Errorf("xlang_go: %s holds %d bytes, cases.json says %d elements", s.File, len(data), n)
		}
		switch s.DType {
		case "F32":
			v := make([]float32, n)
			for i := range v {
				v[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[4*i:]))
			}
			cols := 1
			if len(s.Shape) == 2 {
				cols = s.Shape[1]
			}
			in.f32[name] = &ml.Matrix[float32]{Rows: s.Shape[0], Cols: cols, Data: v}
		case "I32":
			v := make([]int32, n)
			for i := range v {
				v[i] = int32(binary.LittleEndian.Uint32(data[4*i:]))
			}
			in.i32[name] = v
		default:
			return nil, fmt.Errorf("xlang_go: input %s has dtype %s", name, s.DType)
		}
	}
	return in, nil
}

// x is a matrix input, row-major, viewed.
func (in *inputs) x(name string) ml.Array { return in.f32[name] }

// y is a regressor's float targets, or a classifier's integer labels (0 .. classes-1: the core encodes them).
func (in *inputs) y(name string) ml.Array {
	if in.specs[name].Classes > 0 {
		return ml.Vector(in.i32[name])
	}
	return ml.Vector(in.f32[name].Data)
}

func floats[T float32 | float64](xs []T) []float64 {
	out := make([]float64, len(xs))
	for i, x := range xs {
		out[i] = float64(x)
	}
	return out
}

func integers[T int32 | int64 | uint8](xs []T) []int64 {
	out := make([]int64, len(xs))
	for i, x := range xs {
		out[i] = int64(x)
	}
	return out
}

// put writes an output (any form a generated method or accessor returns: a Matrix, a slice or a number) as the
// row-major bytes of `dtype`. The values are the core's; only the container changes (a float32 read as float64 and
// back is the same number).
func put(out, id, name string, v any, dtype string) error {
	var fs []float64
	var is []int64
	switch t := v.(type) {
	case *ml.Matrix[float32]:
		fs = floats(t.Data)
	case *ml.Matrix[float64]:
		fs = floats(t.Data)
	case *ml.Matrix[int32]:
		is = integers(t.Data)
	case *ml.Matrix[int64]:
		is = integers(t.Data)
	case []float32:
		fs = floats(t)
	case []float64:
		fs = floats(t)
	case []int32:
		is = integers(t)
	case []int64:
		is = integers(t)
	case float32:
		fs = []float64{float64(t)}
	case float64:
		fs = []float64{t}
	case int32:
		is = []int64{int64(t)}
	case int64:
		is = []int64{t}
	default:
		return fmt.Errorf("xlang_go: %s.%s: no writer for %T", id, name, v)
	}
	count := len(fs) + len(is)
	var buf []byte
	switch dtype {
	case "F32", "I32":
		buf = make([]byte, 4*count)
	default:
		buf = make([]byte, 8*count)
	}
	for k := 0; k < count; k++ {
		var f float64
		var i int64
		if fs != nil {
			f, i = fs[k], int64(fs[k])
		} else {
			f, i = float64(is[k]), is[k]
		}
		switch dtype {
		case "F32":
			binary.LittleEndian.PutUint32(buf[4*k:], math.Float32bits(float32(f)))
		case "F64":
			binary.LittleEndian.PutUint64(buf[8*k:], math.Float64bits(f))
		case "I32":
			binary.LittleEndian.PutUint32(buf[4*k:], uint32(int32(i)))
		case "I64":
			binary.LittleEndian.PutUint64(buf[8*k:], uint64(i))
		default:
			return fmt.Errorf("xlang_go: %s.%s: dtype %s", id, name, dtype)
		}
	}
	return os.WriteFile(filepath.Join(out, id+"."+name+".bin"), buf, 0o644)
}

func main() {
	if len(os.Args) != 3 {
		fmt.Fprintln(os.Stderr, "usage: xlang_go <cases_dir> <out_dir>")
		os.Exit(2)
	}
	in, err := loadInputs(os.Args[1])
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	failures := 0
	for _, c := range cases {
		status, word := "ok", "ok"
		if err := c.run(in, os.Args[2]); err != nil {
			status, word = err.Error(), "FAILED"
			failures++
		}
		if err := os.WriteFile(filepath.Join(os.Args[2], c.id+".status"), []byte(status), 0o644); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(2)
		}
		fmt.Printf("xlang_go: %s %s\n", c.id, word)
	}
	if failures > 0 {
		os.Exit(1)
	}
}
