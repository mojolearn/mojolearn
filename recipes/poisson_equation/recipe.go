// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// Solve Poisson's equation, laplacian(u) = f, on a periodic square and compare with the exact answer.
package main

import (
	"fmt"
	"log"
	"math"

	"github.com/mojolearn/mojolearn/go/mojolearn"
)

func main() {
	const side = 32
	exact := make([]float64, side*side)
	source := mojolearn.NewMatrix[float32](side, side)
	for k := range exact {
		x, y := 2*math.Pi*float64(k/side)/side, 2*math.Pi*float64(k%side)/side
		exact[k] = math.Sin(x) * math.Cos(2*y)
		source.Data[k] = float32(-5 * exact[k]) // the laplacian of the exact answer: -(1 + 4) u
	}

	answer, err := mojolearn.PdeSpectralPoisson(source, mojolearn.PdeSpectralPoissonLength(mojolearn.Float(2*math.Pi)))
	if err != nil {
		log.Fatal(err)
	}
	output, _ := answer.Get("u")
	u, ok := output.Array.(*mojolearn.Matrix[float32])
	if !ok || u.Rows != side || u.Cols != side {
		log.Fatalf("the field is a %T of another shape", output.Array)
	}
	largest := 0.0
	for k, want := range exact {
		largest = math.Max(largest, math.Abs(float64(u.Data[k])-want))
	}

	fmt.Println("largest error", largest)
	if largest >= 1e-4 {
		log.Fatal("the answer is off")
	}
}
