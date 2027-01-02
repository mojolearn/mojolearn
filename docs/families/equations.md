# Equation systems (`src/equations`)

`integrate.EquationSystem` and `EquationModel`: a model as named quantities and equations, analyzed, checked and written as the saved program a solver
takes. Lane S13, audited and repaired by lane S13a, 2027-01-01. Written, not compiled, not run.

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

**When an equation is solved for an unknown.** It is linear in it, and the coefficient is not 0 whatever `args` become: by its number, by its sign
(`1 + x ** 2`), or by the bounds of its parameters. A parameter without such bounds is divided by only where its 0 would leave the equations of the block
without a solution in any form (the equation holds no other unknown of the block, or no other equation of the block holds this one), and it is not 0 as
declared. So `m * D(v) == f` becomes `f / m`, and in a loop `R * i + w == x`, `w == 2 * i` nothing is divided by `R`. Otherwise the unknown stays in `y`
with its equation (`compiled.mojo` THE PIVOTS).

**The program** holds slices, the operations and one concatenation: no constant matrix, so its size grows as the equations do. Operations of numbers
alone are folded in float64 where the expression is built. A number that float32 cannot hold is refused.

**For an index reduction** (`structure.mojo` FOR AN INDEX REDUCTION says what stays as it is). `Structure.held` is the graph C. C. Pantelides'
algorithm walks (`system_structure`'s `occurrence`: 1 a quantity itself, 2 its derivative), `Structure.matching` and `owner` its matching, `connected`
writes the connections' equations, `Structure.index` is 2 where a reduction is needed, and `Pool` (`expr.mojo`) is the expressions. `system_compile`
refuses such a system in `equations_entry.mojo` `_compile`.

**Gradients.** None of these functions has one: they answer words. The compiled program is differentiated by every solver, in `y0` and `args`.

Tests: `core/schema/verify_lanes.d/equations_s13.json`; fault arms `equations/sabotage/`; the Python operators `python_capi/tests/test_equation_symbols.py`.
