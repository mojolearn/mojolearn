// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// Solve a small linear program and read which constraints are tight.
package main

import (
	"fmt"
	"log"
	"math"

	"github.com/mojolearn/mojolearn/go/mojolearn"
)

// values is the float64 array an answer holds under name.
func values(answer mojolearn.Outputs, name string) []float64 {
	output, _ := answer.Get(name)
	array, ok := output.Array.(*mojolearn.Matrix[float64])
	if !ok {
		log.Fatalf("%s is a %T", name, output.Array)
	}
	return array.Data
}

func main() {
	cost := []float64{-1, -2} // minimize -x1 - 2 x2, that is, maximize x1 + 2 x2
	// x1 + x2 <= 4 and x1 + 3 x2 <= 6, both x >= 0
	limits := mojolearn.NewMatrix[float64](2, 2)
	copy(limits.Data, []float64{1, 1, 1, 3})
	boundsAbove := mojolearn.Vector([]float64{4, 6})

	result, err := mojolearn.OptimizeLinprog(mojolearn.Vector(cost), limits, boundsAbove, nil, nil, nil)
	if err != nil {
		log.Fatal(err)
	}
	x, slack := values(result, "x"), values(result, "slack")

	fmt.Println("x", x, "slack", slack)
	if math.Abs(x[0]-3) >= 1e-6 || math.Abs(x[1]-1) >= 1e-6 || math.Abs(cost[0]*x[0]+cost[1]*x[1]+5) >= 1e-6 {
		log.Fatal("the vertex is off")
	}
	if math.Abs(slack[0]) >= 1e-6 || math.Abs(slack[1]) >= 1e-6 {
		log.Fatal("both constraints should be tight")
	}
}
