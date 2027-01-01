# Equation systems (`src/equations`)

`integrate.EquationSystem` and `EquationModel`: a model as named quantities and equations, analyzed, checked and written as the saved program a solver
takes. Lane S13, 2027-01-01. Written, not compiled, not run.

| file | what it holds |
|---|---|
| `expr.mojo` | the nodes of an expression, folding where a node is made, substitution, the linear rule, the text of an expression |
| `parse.mojo` | an equation's text read |
| `units.mojo` | units read, the dimensions of an equation |
| `system.mojo` | what is declared, components, connections, the array an object holds |
| `structure.mojo` | the connections' equations, the graph, matching, subsystems, blocks, the structural index, what is missing |
| `compiled.mojo` | the elimination, the forms, the program, the compiled system's array, the description |
| `equations_entry.mojo` | the table `mojolearn.integrate.equations.v1` |

**Host by nature of the data.** The input is a model's text, a few words. No array of data enters, nothing of it is left for a solver's step but the
program, and the program runs where its solver runs. The matching and the components are the library's own graph functions, called by name.

**When an equation is solved for its unknown.** It is linear in it, and the coefficient is never 0: it holds numbers and parameters alone and is
not 0 at their declared values, or its sign says so (`1 + x ** 2`). A coefficient that may pass through 0, a state for one, is never divided by: the
unknown stays in `y` with its equation. A parameter in a coefficient must not be moved to 0 by a fit; give it a bound.

**For an index reduction.** `Structure.held` is the graph C. C. Pantelides' algorithm walks (`system_structure`'s `occurrence`: 1 a quantity itself, 2
its derivative), `connected` writes the connections' equations, and `Structure.index` is 2 where it is needed. `system_compile` refuses such a system.

**Gradients.** None of these functions has one: they answer words. The compiled program is differentiated by every solver, in `y0` and `args`.

Tests: `core/schema/verify_lanes.d/equations_s13.json`; fault arms `equations/sabotage/`; the Python operators `python_capi/tests/test_equation_symbols.py`.
