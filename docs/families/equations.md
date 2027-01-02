# Equation systems (`src/equations`)

`integrate.EquationSystem` and `EquationModel`: a model as named quantities and equations, analyzed, checked and written as the saved program a solver
takes. Lane S13, audited and repaired by lane S13a, 2027-01-01. Written, not compiled, not run.

| file | what it holds |
|---|---|
| `expr.mojo` | the nodes of an expression, folding where a node is made, substitution, the linear rule, the text of an expression |
| `parse.mojo` | an equation's text read |
| `units.mojo` | units read, the dimensions of an expression, and what an equation says of a unit nobody declared |
| `dimensions.mojo` | the one check of an equation's dimensions, for a compile (the first that does not fit) and for the report (`system_dimensions`) |
| `terms.mojo` | an expression as a sum of terms, like ones joined |
| `conserved.mojo` | the linear quantities the equations conserve, the declared ones, and whether the equations show them conserved |
| `system.mojo` | what is declared, components, connections, the array an object holds |
| `structure.mojo` | the connections' equations, the graph, matching, subsystems, blocks, the structural index, what is missing |
| `orders.mojo` | how often each equation is differentiated, the structural index |
| `reduction.mojo` | the quantities and the differentiated equations, the states chosen, the start, the system of index 1, the programs `projection` and `selection` |
| `asked.mojo` | `linalg.qr`, `optimize.root` and `kinetics.network_structure`, called by name |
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

**An index above 1** (lane S14, 2027-01-01; written, not compiled, not run). Where `Structure.index` is 2, `_compile` goes through `reduction.mojo` and on with a
system of index 1, which the elimination takes like any other. `orders.mojo`: how often each equation is differentiated (C. C. Pantelides, 1988),
each round one matching, over `Structure.held`. `expr.mojo` `Pool.moved`: the derivative of an expression by the chain rule over its nodes; the time's for the
differentiated equations, a symbol's for the Jacobians. Three methods, one choice of states (`Reduction.chosen`):

| `index_reduction` | what is integrated | the constraint |
|---|---|---|
| `dummy_derivatives` | as many quantities as there are degrees of freedom, chosen by QR with pivoting at the start | kept, with its derivatives: no drift |
| `stabilization` | every declared state | its last derivative with Baumgarte's terms: an error dies out |
| `projection` | every declared state | its last derivative; the program `projection` takes y back at the end of every step, as a solver's `reset` with `reset_steps` |

A choice of states holds as long as the chosen columns stay independent. The program `selection` is an event that crosses 0 before they do not; the rule is to
end the integration there, compile again with `initial_names` and `initial`, and go on. A motion that leaves every choice is one solve by `projection`, which
chooses none (`reduction.mojo` WHERE THE CHOICE STOPS BEING GOOD says why a choice does not change inside one). `fixed` names the quantities that hold at the start; a matching of the
rest says first whether the equations and all their derivatives determine it, and `optimize.root` finds it. `asked.mojo` holds the two calls of other families
(`linalg.qr`, `optimize.root`), by name.

Limits. A constraint whose projection would move a state that the equations give in no closed form is refused for `projection`. Where `abs`, `relu`, `minimum` or `maximum` turn, a derivative in time is that of one side.

**Dimensions as a report** (lane w1469, 2027-01-02; written, not compiled, not run). `system_dimensions` answers every equation's two dimensions, every misfit in words,
and of each name its unit: declared, inferred from the equations, or unknown. The equations are read again while one of them tells a unit, so a chain of
unknowns resolves. A compile infers nothing and refuses only what was declared against itself.

**What is conserved** (lane w1469). Each equation is a sum of terms 0 = sum of number times atoms. A combination of equations in which every term but those of the form
p(args) D(x) cancels is a linear quantity sum p x that never changes. The combinations are the left null space of the matrix (equations by terms), found in whole
numbers by `kinetics.network_structure`, whose laws a reaction network's are already; the matrix' rows and columns are scaled to whole numbers up to 1000 first, and a
term whose numbers are in no such ratio is left out of every law, so a law may be missed and none is made up (numbers that agree to 1e-14 of themselves count as one).
The elimination holds (equations, terms + equations) whole numbers, at most 16777216 of them, 128 MiB: beyond it the search is refused. The equations are read twice, the second time
multiplied by the parameters they are divided by. `system_conserve` declares any other quantity (an energy); `shown` says whether its derivative along the compiled
equations, as an expression, has no term left: a proof where it is true, with no number put in for a state or a parameter. `compile(conserved=True)` writes them all as the program `conserved`, which `integrate.invariant_drift` evaluates along a solution
(docs/families/invariants.md). A compile without it looks for nothing.

**Gradients.** None of these functions has one: they answer words. The compiled program is differentiated by every solver, in `y0` and `args`.

Tests: `core/schema/verify_lanes.d/equations_s13.json`, `equations_s14.json`, `equations_s14a.json`, and `residual.dae-pendulum` of `property_tests.tsv`; fault arms `equations/sabotage/`; the Python operators `python_capi/tests/test_equation_symbols.py`.
