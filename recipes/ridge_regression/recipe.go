// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// Fit a ridge regression and recover the coefficients that made the data.
package main

import (
	"fmt"
	"log"
	"math"

	"github.com/mojolearn/mojolearn/go/mojolearn"
)

func must[T any](v T, err error) T {
	if err != nil {
		log.Fatal(err)
	}
	return v
}

func main() {
	// 125 rows of a 5 x 5 x 5 grid, y = 2 a - b + 0.5 c + 3
	x := mojolearn.NewMatrix[float32](125, 3)
	y := make([]float32, 125)
	for i := range y {
		a, b, c := float32(i%5), float32(i/5%5), float32(i/25)
		copy(x.Row(i), []float32{a, b, c})
		y[i] = 2*a - b + 0.5*c + 3
	}

	model := must(mojolearn.NewRidge(mojolearn.RidgeParams{Alpha: mojolearn.Some(0.1)}))
	defer model.Release()
	if err := model.Fit(x, mojolearn.Vector(y)); err != nil {
		log.Fatal(err)
	}
	coef := must(model.Coef()).Data
	intercept := must(model.Intercept())[0]
	r2 := must(model.Score(x, mojolearn.Vector(y)))

	fmt.Println("coef", coef, "intercept", intercept, "R2", r2)
	for j, want := range []float64{2, -1, 0.5} {
		if math.Abs(float64(coef[j])-want) >= 0.01 {
			log.Fatal("a coefficient is off")
		}
	}
	if math.Abs(intercept-3) >= 0.01 || r2 <= 0.999 {
		log.Fatal("the fit is off")
	}
}
